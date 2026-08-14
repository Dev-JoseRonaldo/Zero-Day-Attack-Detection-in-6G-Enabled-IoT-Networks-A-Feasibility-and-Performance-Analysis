#!/usr/bin/env python3
"""
Isolation Forest (S5 in the paper): inference script for the Khadas VIM4
==========================================================================
Reference : Lee & Zhang (2025), ACSAC Workshops
Dataset   : CICIoT2023 (39 features, 33 attack types)
Protocol  : Zero-Day Level 1 (benign-only training)

Deployment:
    - Model    : sklearn IsolationForest serialized with joblib
    - Inference: pure sklearn on CPU (Cortex-A73 @ 2.2 GHz)
    - No TFLite / NPU, since the IF needs no hardware accelerator

Note: the `s6_` file prefix comes from the original experiment numbering and
is preserved so that the published code matches what was executed on the board.

Usage:
    python3 s6_vim4_inference.py \
        --model      ../artifacts/isolation_forest.joblib \
        --scaler     ../artifacts/scaler.pkl \
        --threshold  ../artifacts/threshold.json \
        --data       /path/to/CICIoT2023/

    # Latency benchmark only (no full evaluation):
    python3 s6_vim4_inference.py \
        --model     ../artifacts/isolation_forest.joblib \
        --scaler    ../artifacts/scaler.pkl \
        --threshold ../artifacts/threshold.json \
        --data      /path/to/CICIoT2023/ \
        --latency-only

Reference results (Lee & Zhang, 2025, on a Ryzen 9 5900):
    AUC-ROC  : 92.96 ± 1.05%
    F1-Score : 32.99 ± 10.50%
    ZDR      : 20.26 ± 8.10%   (critically low, an intentional baseline)
    Latency  : 0.002 ms/sample
    Model    : 857 KB
"""

import argparse
import json
import os
import sys
import time
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score,
    roc_curve, confusion_matrix
)

warnings.filterwarnings('ignore')

# ── Feature list (identical to training) ──────────────────────────────────────
FEATURES_39 = [
    'Header_Length', 'Protocol Type', 'Time_To_Live',
    'Rate',
    'fin_flag_number', 'syn_flag_number', 'rst_flag_number',
    'psh_flag_number', 'ack_flag_number', 'ece_flag_number',
    'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count',
    'rst_count',
    'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC',
    'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv',
    'LLC', 'Tot sum', 'Min', 'Max', 'AVG', 'Std',
    'Tot size', 'IAT', 'Number', 'Variance'
]


# =============================================================================
# RESOURCE MONITORING
# =============================================================================

class ResourceMonitor:
    """
    Collects CPU%, RAM (RSS) and CPU temperature in the background.
    Follows the monitoring protocol defined for the experiment plan.
    """

    def __init__(self, sample_interval: float = 0.1):
        self.interval = sample_interval
        self._cpu:  list[float] = []
        self._ram:  list[float] = []
        self._temp: list[float] = []
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _collect(self):
        try:
            import psutil
            proc = psutil.Process(os.getpid())
            use_psutil = True
        except ImportError:
            use_psutil = False

        while self._running:
            # CPU %
            try:
                if use_psutil:
                    import psutil as ps
                    self._cpu.append(ps.cpu_percent(interval=None))
                else:
                    self._cpu.append(0.0)
            except Exception:
                self._cpu.append(0.0)

            # RAM (RSS) in MB
            try:
                if use_psutil:
                    self._ram.append(proc.memory_info().rss / 1024 ** 2)
                else:
                    # Fallback via /proc/<pid>/status
                    with open(f'/proc/{os.getpid()}/status') as fh:
                        for line in fh:
                            if line.startswith('VmRSS:'):
                                self._ram.append(int(line.split()[1]) / 1024)
                                break
            except Exception:
                self._ram.append(0.0)

            # Temperature (°C)
            self._temp.append(self._read_temp())
            time.sleep(self.interval)

    @staticmethod
    def _read_temp() -> float:
        """Reads the temperature via sysfs, which works on the VIM4 (Linux 5.15)."""
        zones = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
        if zones:
            try:
                return int(zones[0].read_text().strip()) / 1000.0
            except Exception:
                pass
        return 0.0

    def summary(self) -> dict:
        def _safe_mean(lst): return round(sum(lst) / len(lst), 2) if lst else 0.0
        def _safe_max(lst):  return round(max(lst), 2) if lst else 0.0

        return {
            'cpu_mean_pct': _safe_mean(self._cpu),
            'cpu_peak_pct': _safe_max(self._cpu),
            'ram_peak_mb':  _safe_max(self._ram),
            'ram_mean_mb':  _safe_mean(self._ram),
            'temp_peak_c':  _safe_max(self._temp),
        }


# =============================================================================
# DATA LOADING
# =============================================================================

def load_benign_chunked(data_dir: Path, features: list,
                         chunksize: int = 100_000) -> np.ndarray:
    """
    Loads only benign traffic, used for the FPR evaluation.
    Reads in chunks to save RAM.
    """
    benign_csvs = sorted(data_dir.glob('Benign*/*.csv'))
    if not benign_csvs:
        benign_csvs = sorted(data_dir.glob('*enign*/*.csv'))
    if not benign_csvs:
        raise FileNotFoundError(f'Nenhum CSV benigno encontrado em {data_dir}')

    print(f'  Arquivos benignos: {len(benign_csvs)}')
    chunks = []
    for csv_path in benign_csvs:
        for chunk in pd.read_csv(csv_path, usecols=features,
                                  chunksize=chunksize, low_memory=False):
            for c in features:
                if c in chunk.columns:
                    chunk[c] = pd.to_numeric(chunk[c], errors='coerce')
            avail = [c for c in features if c in chunk.columns]
            chunk = chunk[avail].dropna()
            if len(chunk) > 0:
                arr = chunk.values.astype(np.float64)
                arr = arr[np.isfinite(arr).all(axis=1)]
                if len(arr) > 0:
                    chunks.append(arr)

    if not chunks:
        raise ValueError('Nenhum dado benigno válido encontrado!')
    return np.concatenate(chunks, axis=0)


def index_attack_csvs(data_dir: Path) -> dict:
    """Indexes the attack CSVs by category without loading them into RAM."""
    attack_index: dict[str, list[Path]] = {}
    for csv_path in sorted(data_dir.glob('*/*.csv')):
        folder = csv_path.parent.name
        if 'benign' in folder.lower():
            continue
        attack_index.setdefault(folder, []).append(csv_path)
    return attack_index


def load_attack_category(csv_paths: list, features: list,
                          max_samples: int = 200_000,
                          chunksize: int = 100_000) -> np.ndarray:
    """Loads one attack category, capped at a maximum number of samples."""
    chunks = []
    total  = 0
    for csv_path in csv_paths:
        if total >= max_samples:
            break
        for chunk in pd.read_csv(csv_path, usecols=features,
                                  chunksize=chunksize, low_memory=False):
            for c in features:
                if c in chunk.columns:
                    chunk[c] = pd.to_numeric(chunk[c], errors='coerce')
            avail = [c for c in features if c in chunk.columns]
            chunk = chunk[avail].dropna()
            if len(chunk) > 0:
                remaining = max_samples - total
                arr = chunk.values[:remaining].astype(np.float64)
                arr = arr[np.isfinite(arr).all(axis=1)]
                if len(arr) > 0:
                    chunks.append(arr)
                    total += len(arr)
            if total >= max_samples:
                break
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, len(features)), np.float64)


# =============================================================================
# ANOMALY SCORE
# =============================================================================

def anomaly_score(model, X: np.ndarray) -> np.ndarray:
    """
    Isolation Forest anomaly score.

    score_samples is negated so that HIGHER = MORE ANOMALOUS, keeping the
    same convention as the reconstruction MSE of autoencoders S1-S4.

    score_samples returns values in (-inf, 0]:
      - close to 0     -> benign  (long path to isolate)
      - very negative  -> anomaly (short path to isolate)

    After negation:
      - close to 0     -> benign
      - positive value -> anomaly
    """
    return -model.score_samples(X)


# =============================================================================
# LATENCY BENCHMARK
# =============================================================================

def measure_latency(model, X_bench: np.ndarray,
                    n_warmup: int = 50,
                    n_measure: int = 500) -> dict:
    """
    Measures per-sample inference latency (batch=1).

    Protocol:
    - n_warmup warmup samples (discarded)
    - n_measure samples timed individually
    - Uses the high-resolution time.perf_counter()

    Args:
        model     : loaded IsolationForest
        X_bench   : normalized array [N, 39]; the first samples are used
        n_warmup  : number of warmup inferences
        n_measure : number of timed inferences

    Returns:
        dict with latency_mean_ms, p50, p95, p99 and throughput_fps
    """
    n_avail = len(X_bench)
    if n_avail < n_warmup + n_measure:
        print(f'  Aviso: apenas {n_avail} amostras disponíveis para benchmark '
              f'(solicitado warmup={n_warmup} + measure={n_measure})')
        n_warmup  = min(n_warmup,  n_avail // 4)
        n_measure = min(n_measure, n_avail - n_warmup)

    # Warmup, loading caches and allocating sklearn internal buffers
    print(f'  Aquecimento: {n_warmup} inferências...')
    for i in range(n_warmup):
        _ = anomaly_score(model, X_bench[i:i+1])

    # Measurement
    print(f'  Medindo: {n_measure} inferências individuais...')
    times_ms: list[float] = []
    for i in range(n_measure):
        idx = i % n_avail          # wraps around if needed
        t0  = time.perf_counter()
        _   = anomaly_score(model, X_bench[idx:idx+1])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    mean_ms = sum(times_ms) / len(times_ms)

    return {
        'latency_mean_ms':  round(mean_ms, 4),
        'latency_std_ms':   round(float(np.std(times_ms)), 4),
        'latency_p50_ms':   round(times_sorted[len(times_sorted) // 2], 4),
        'latency_p95_ms':   round(times_sorted[int(len(times_sorted) * 0.95)], 4),
        'latency_p99_ms':   round(times_sorted[int(len(times_sorted) * 0.99)], 4),
        'latency_min_ms':   round(times_sorted[0], 4),
        'latency_max_ms':   round(times_sorted[-1], 4),
        'throughput_fps':   round(1000.0 / mean_ms, 1),
        'n_warmup':         n_warmup,
        'n_measure':        n_measure,
    }


def measure_batch_latency(model, X_bench: np.ndarray,
                           batch_sizes: list[int] = None) -> dict:
    """
    Measures latency and throughput across batch sizes.
    Used for the batch-size sweep reported in the paper.
    """
    if batch_sizes is None:
        batch_sizes = [1, 10, 100, 1000]

    results = {}
    for bs in batch_sizes:
        n_batches = min(200, len(X_bench) // max(bs, 1))
        if n_batches < 10:
            print(f'  Batch {bs}: dados insuficientes, pulando.')
            continue

        times_ms = []
        for i in range(n_batches):
            start = (i * bs) % len(X_bench)
            end   = min(start + bs, len(X_bench))
            batch = X_bench[start:end]
            t0    = time.perf_counter()
            _     = anomaly_score(model, batch)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(elapsed_ms)

        mean_batch_ms  = sum(times_ms) / len(times_ms)
        latency_per_sample = mean_batch_ms / bs
        throughput     = bs * 1000.0 / mean_batch_ms

        results[f'batch_{bs}'] = {
            'batch_size'            : bs,
            'latency_batch_mean_ms' : round(mean_batch_ms, 4),
            'latency_per_sample_ms' : round(latency_per_sample, 5),
            'throughput_fps'        : round(throughput, 1),
        }
        print(f'  Batch {bs:>5}: {latency_per_sample:.5f} ms/amostra | '
              f'{throughput:>10.1f} fps')

    return results


# =============================================================================
# STREAMING EVALUATION
# =============================================================================

def evaluate_streaming(model, scaler,
                        X_benign_test: np.ndarray,
                        attack_index: dict,
                        features: list,
                        threshold: float,
                        max_samples_per_cat: int = 200_000) -> tuple[dict, tuple]:
    """
    Evaluates the Isolation Forest against every attack category
    without holding the whole dataset in RAM.

    Returns:
        (metrics_dict, (fpr_curve, tpr_curve))
    """
    # Scores of the benign test set (X_benign_test arrives already scaled from main())
    print('  Calculando scores no conjunto benigno de teste...')
    scores_benign = anomaly_score(model, X_benign_test)

    per_category      = {}
    all_attack_scores = []
    n_cats = len(attack_index)

    print(f'  Avaliando {n_cats} categorias de ataque (streaming)...')
    for idx, (cat_name, csv_paths) in enumerate(attack_index.items(), 1):
        print(f'  [{idx:2d}/{n_cats}] {cat_name}', end=' ', flush=True)

        X_cat_raw = load_attack_category(csv_paths, features, max_samples_per_cat)
        if len(X_cat_raw) == 0:
            print('— sem dados, pulando.')
            continue

        X_cat_sc = np.clip(scaler.transform(X_cat_raw), -1e4, 1e4).astype(np.float32)
        X_cat_sc = X_cat_sc[np.isfinite(X_cat_sc).all(axis=1)]
        if len(X_cat_sc) == 0:
            print('— sem dados válidos após limpeza.')
            continue

        scores_cat = anomaly_score(model, X_cat_sc)
        zdr_cat    = float((scores_cat > threshold).mean())

        per_category[cat_name] = {
            'ZDR'        : round(zdr_cat, 4),
            'n'          : int(len(scores_cat)),
            'mean_score' : round(float(scores_cat.mean()), 5),
            'max_score'  : round(float(scores_cat.max()), 5),
        }
        all_attack_scores.append(scores_cat)

        print(f'ZDR={zdr_cat*100:5.1f}%  n={len(scores_cat):,}')
        del X_cat_raw, X_cat_sc, scores_cat  # frees RAM

    if not all_attack_scores:
        raise RuntimeError('Nenhum dado de ataque carregado com sucesso.')

    scores_attack = np.concatenate(all_attack_scores)
    y_true   = np.concatenate([np.zeros(len(scores_benign)),
                                np.ones(len(scores_attack))])
    y_scores = np.concatenate([scores_benign, scores_attack])
    y_pred   = (y_scores > threshold).astype(int)

    auc_roc = roc_auc_score(y_true, y_scores)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    recall  = recall_score(y_true, y_pred, zero_division=0)
    prec    = precision_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr_val  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_scores)

    metrics = {
        'AUC_ROC'     : round(float(auc_roc), 4),
        'F1_Score'    : round(float(f1), 4),
        'ZDR_Recall'  : round(float(recall), 4),
        'FPR'         : round(float(fpr_val), 4),
        'Precision'   : round(float(prec), 4),
        'Accuracy'    : round(float(accuracy), 4),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
        'threshold'   : float(threshold),
        'per_category': per_category,
    }
    return metrics, (fpr_curve, tpr_curve)


# =============================================================================
# ENTRY POINT PRINCIPAL
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='S6 Isolation Forest — inferência no Khadas VIM4'
    )
    parser.add_argument('--model',        required=True,
                        help='Caminho para isolation_forest.joblib')
    parser.add_argument('--scaler',       required=True,
                        help='Caminho para scaler.pkl')
    parser.add_argument('--threshold',    required=True,
                        help='Caminho para threshold.json')
    parser.add_argument('--data',         required=True,
                        help='Diretório raiz do CICIoT2023 (com subpastas)')
    parser.add_argument('--output',       default='./s6_vim4_results.json',
                        help='Arquivo de saída JSON (default: s6_vim4_results.json)')
    parser.add_argument('--max-samples',  type=int, default=200_000,
                        help='Amostras máximas por categoria de ataque (default: 200000)')
    parser.add_argument('--n-warmup',     type=int, default=50,
                        help='Inferências de aquecimento para benchmark (default: 50)')
    parser.add_argument('--n-measure',    type=int, default=500,
                        help='Inferências medidas para latência (default: 500)')
    parser.add_argument('--latency-only', action='store_true',
                        help='Só mede latência, sem avaliação completa')
    parser.add_argument('--batch-sweep',  action='store_true',
                        help='Mede throughput para batch sizes {1,10,100,1000}')
    return parser.parse_args()


def main():
    args = parse_args()

    print()
    print('=' * 65)
    print('  S6 — Isolation Forest  |  Khadas VIM4 Inference')
    print('=' * 65)

    # ── 1. Load artifacts ──────────────────────────────────────────────────
    print('\n[1/5] Carregando artefatos...')
    model_path     = Path(args.model)
    scaler_path    = Path(args.scaler)
    threshold_path = Path(args.threshold)

    for p in [model_path, scaler_path, threshold_path]:
        if not p.exists():
            print(f'ERRO: arquivo não encontrado: {p}')
            sys.exit(1)

    # Isolation Forest (joblib)
    t0 = time.perf_counter()
    iso_forest = joblib.load(str(model_path))
    load_time_ms = (time.perf_counter() - t0) * 1000.0
    model_size_kb = os.path.getsize(model_path) / 1024

    print(f'  Modelo       : {model_path.name}  ({model_size_kb:.1f} KB)'
          f'  [carregado em {load_time_ms:.1f} ms]')
    print(f'  n_estimators : {iso_forest.n_estimators}')
    print(f'  contamination: {iso_forest.contamination}')

    # StandardScaler
    scaler = joblib.load(str(scaler_path))
    print(f'  Scaler       : {scaler_path.name}')

    # Threshold
    with open(threshold_path) as fh:
        threshold_data = json.load(fh)
    threshold = float(threshold_data['threshold'])
    fpr_target = float(threshold_data.get('fpr_target', 0.05))
    print(f'  Threshold    : {threshold:.4f}  (FPR alvo {fpr_target*100:.0f}%)')

    # ── 2. Index the dataset ───────────────────────────────────────────────
    print('\n[2/5] Indexando CICIoT2023...')
    data_dir = Path(args.data)
    if not data_dir.exists():
        print(f'ERRO: diretório de dados não encontrado: {data_dir}')
        sys.exit(1)

    print('  Carregando dados benignos...')
    X_benign = load_benign_chunked(data_dir, FEATURES_39)
    X_benign_sc = np.clip(scaler.transform(X_benign), -1e4, 1e4).astype(np.float32)
    X_benign_sc = X_benign_sc[np.isfinite(X_benign_sc).all(axis=1)]

    # Uses 22% of the benign traffic as test set (same split as training)
    np.random.seed(42)
    np.random.shuffle(X_benign_sc)
    n_test = int(len(X_benign_sc) * 0.22)
    X_test_sc = X_benign_sc[:n_test]
    print(f'  Benigno teste: {len(X_test_sc):,} amostras ({n_test/len(X_benign_sc)*100:.1f}%)')

    attack_index = index_attack_csvs(data_dir)
    print(f'  Categorias de ataque indexadas: {len(attack_index)}')

    # ── 3. Latency benchmark ───────────────────────────────────────────────
    print(f'\n[3/5] Benchmark de latência (batch=1)...')
    monitor_lat = ResourceMonitor(sample_interval=0.05)
    monitor_lat.start()

    latency_results = measure_latency(
        iso_forest, X_test_sc,
        n_warmup=args.n_warmup,
        n_measure=args.n_measure
    )

    monitor_lat.stop()
    resources_lat = monitor_lat.summary()

    print(f'\n  ── Latência (batch=1) ──')
    print(f'  Média    : {latency_results["latency_mean_ms"]:.4f} ms/amostra '
          f'(ref: 0.002 ms)')
    print(f'  P50      : {latency_results["latency_p50_ms"]:.4f} ms')
    print(f'  P95      : {latency_results["latency_p95_ms"]:.4f} ms')
    print(f'  P99      : {latency_results["latency_p99_ms"]:.4f} ms')
    print(f'  Throughput: {latency_results["throughput_fps"]:.1f} amostras/s')
    print(f'  RAM pico  : {resources_lat["ram_peak_mb"]:.1f} MB')
    print(f'  CPU pico  : {resources_lat["cpu_peak_pct"]:.1f}%')
    print(f'  Temp pico : {resources_lat["temp_peak_c"]:.1f} °C')

    # ── Batch-size sweep (optional) ───────────────────────────────────────
    batch_results = {}
    if args.batch_sweep:
        print(f'\n  ── Batch Size Sweep ──')
        batch_results = measure_batch_latency(
            iso_forest, X_test_sc,
            batch_sizes=[1, 10, 100, 1000]
        )

    if args.latency_only:
        # Fast path: benchmark only, no full evaluation
        final_results = {
            'solution'   : 'S6_IsolationForest',
            'mode'       : 'latency_only',
            'model_path' : str(model_path),
            'model_size_kb': round(model_size_kb, 1),
            'latency'    : latency_results,
            'resources_during_latency': resources_lat,
            'batch_sweep': batch_results,
        }
        _save_and_print(final_results, args.output)
        return

    # ── 4. Full evaluation (streaming) ────────────────────────────────────
    print(f'\n[4/5] Avaliação streaming (todas as categorias)...')
    monitor_eval = ResourceMonitor(sample_interval=0.1)
    monitor_eval.start()
    t_eval_start = time.perf_counter()

    eval_metrics, (fpr_curve, tpr_curve) = evaluate_streaming(
        iso_forest, scaler, X_test_sc,
        attack_index, FEATURES_39, threshold,
        max_samples_per_cat=args.max_samples
    )

    eval_time_s = time.perf_counter() - t_eval_start
    monitor_eval.stop()
    resources_eval = monitor_eval.summary()

    # ── 5. Print and save results ──────────────────────────────────────────
    print(f'\n[5/5] Resultados finais...')
    print()
    print('=' * 65)
    print('  MÉTRICAS GLOBAIS — S6 Isolation Forest  (VIM4)')
    print('=' * 65)
    print(f"  AUC-ROC  : {eval_metrics['AUC_ROC']*100:6.2f}%  "
          f"(ref Lee&Zhang: 92.96 ± 1.05%)")
    print(f"  F1-Score : {eval_metrics['F1_Score']*100:6.2f}%  "
          f"(ref: 32.99 ± 10.50%)")
    print(f"  ZDR      : {eval_metrics['ZDR_Recall']*100:6.2f}%  "
          f"(ref: 20.26 ± 8.10% — criticamente baixo)")
    print(f"  FPR      : {eval_metrics['FPR']*100:6.2f}%")
    print(f"  Precision: {eval_metrics['Precision']*100:6.2f}%")
    print(f"  Accuracy : {eval_metrics['Accuracy']*100:6.2f}%")
    print('=' * 65)
    print()
    print('  Recursos (inferência)        | Benchmark latência')
    print(f"  RAM pico : {resources_eval['ram_peak_mb']:7.1f} MB         | "
          f"Latência média: {latency_results['latency_mean_ms']:.4f} ms")
    print(f"  CPU pico : {resources_eval['cpu_peak_pct']:7.1f}%          | "
          f"Throughput    : {latency_results['throughput_fps']:.1f} fps")
    print(f"  Temp pico: {resources_eval['temp_peak_c']:7.1f} °C         | "
          f"P95           : {latency_results['latency_p95_ms']:.4f} ms")
    print()
    print(f'  Tempo de avaliação total: {eval_time_s:.1f}s')
    print(f'  Tamanho do modelo      : {model_size_kb:.1f} KB (ref: 857 KB)')
    print('=' * 65)
    print()

    # Top categories by ZDR
    print('  ZDR por categoria (top 10 mais detectadas):')
    sorted_cats = sorted(eval_metrics['per_category'].items(),
                         key=lambda x: x[1]['ZDR'], reverse=True)
    for cat, info in sorted_cats[:10]:
        bar = '█' * int(info['ZDR'] * 20)
        print(f"  {cat:<35} {info['ZDR']*100:5.1f}% {bar}")

    print()
    print('  ZDR por categoria (10 menos detectadas):')
    for cat, info in sorted_cats[-10:]:
        bar = '█' * int(info['ZDR'] * 20)
        print(f"  {cat:<35} {info['ZDR']*100:5.1f}% {bar}")

    # Assemble the final result
    final_results = {
        'solution'         : 'S6_IsolationForest',
        'reference_paper'  : 'Lee & Zhang (2025), ACSAC Workshops',
        'dataset'          : 'CICIoT2023',
        'protocol'         : 'Zero-Day Nível 1 (benign-only)',
        'hardware'         : 'Khadas VIM4 (Amlogic A311D2, Cortex-A73 @ 2.2 GHz)',
        'deployment'       : 'sklearn CPU (sem TFLite/NPU)',

        'model': {
            'path'         : str(model_path),
            'size_kb'      : round(model_size_kb, 1),
            'n_estimators' : iso_forest.n_estimators,
            'load_time_ms' : round(load_time_ms, 2),
        },

        'threshold': {
            'value'        : float(threshold),
            'fpr_target'   : float(fpr_target),
        },

        'detection_metrics': {k: v for k, v in eval_metrics.items()
                              if k != 'per_category'},

        'per_category'     : eval_metrics['per_category'],

        'latency_batch1'   : latency_results,
        'batch_sweep'      : batch_results,

        'resources_inference': resources_eval,
        'resources_latency'  : resources_lat,

        'eval_time_s'      : round(eval_time_s, 2),

        'reference_results': {
            'AUC_ROC'      : '92.96 ± 1.05%',
            'F1_Score'     : '32.99 ± 10.50%',
            'ZDR_Recall'   : '20.26 ± 8.10%',
            'latency_ms'   : 0.002,
            'model_size_kb': 857,
            'hardware'     : 'AMD Ryzen 9 5900',
        },
    }

    _save_and_print(final_results, args.output)


def _save_and_print(results: dict, output_path: str):
    """Saves the results as JSON and prints the path."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as fh:
        json.dump(results, fh, indent=2)
    print(f'\nResultados salvos em: {out_path}')


if __name__ == '__main__':
    main()
