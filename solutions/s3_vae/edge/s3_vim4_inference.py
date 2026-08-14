#!/usr/bin/env python3
"""
S3 Variational Autoencoder (VAE): inference script for the Khadas VIM4 (PyTorch/ONNX)
=================================================================================
Reference : Gond et al. (2025), TENCON, adapted (Phase 1 only, CICIoT2023)
Dataset   : CICIoT2023 (39 features, 33 attack types)
Protocol  : Zero-Day Level 1 (benign-only training)

Inference runtime: onnxruntime (CPU, or NNAPI for the VIM4 NPU)
  - CPU:  onnxruntime with CPUExecutionProvider (FP32)
  - NPU:  onnxruntime with NnapiExecutionProvider (requires a quantized INT8 ONNX)

Usage:
    # CPU (FP32)
    python3 s3_vim4_inference.py \
        --model     ../artifacts/s3_vae.onnx \
        --scaler    ../artifacts/scaler.pkl \
        --threshold ../artifacts/threshold.json \
        --data      /path/to/CICIoT2023/

    # NPU via NNAPI (requires an INT8 model)
    python3 s3_vim4_inference.py \
        --model     ../artifacts/s3_vae_int8.onnx \
        --scaler    ../artifacts/scaler.pkl \
        --threshold ../artifacts/threshold.json \
        --data      /path/to/CICIoT2023/ \
        --use-nnapi

    # Latency benchmark only
    python3 s3_vim4_inference.py \
        --model     ../artifacts/s3_vae.onnx \
        --scaler    ../artifacts/scaler.pkl \
        --threshold ../artifacts/threshold.json \
        --data      /path/to/CICIoT2023/ \
        --latency-only

Results obtained in this work (Colab, 5 seeds, full test set):
    AUC-ROC  : 99.38%
    F1-Score : 98.83%
    ZDR      : 97.69%
    Training : 254 s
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

# ── Features (identical to training) ─────────────────────────────────────────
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
    """Collects CPU%, RAM and temperature from a background thread."""

    def __init__(self, sample_interval: float = 0.1):
        self.interval = sample_interval
        self._cpu:  list = []
        self._ram:  list = []
        self._temp: list = []
        self._running = False
        self._thread = None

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
            try:
                if use_psutil:
                    import psutil as ps
                    self._cpu.append(ps.cpu_percent(interval=None))
                    self._ram.append(proc.memory_info().rss / 1024 ** 2)
                else:
                    self._cpu.append(0.0)
                    with open(f'/proc/{os.getpid()}/status') as fh:
                        for line in fh:
                            if line.startswith('VmRSS:'):
                                self._ram.append(int(line.split()[1]) / 1024)
                                break
            except Exception:
                self._cpu.append(0.0)
                self._ram.append(0.0)
            self._temp.append(self._read_temp())
            time.sleep(self.interval)

    @staticmethod
    def _read_temp() -> float:
        zones = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
        if zones:
            try:
                return int(zones[0].read_text().strip()) / 1000.0
            except Exception:
                pass
        return 0.0

    def summary(self) -> dict:
        def mean(lst): return round(sum(lst) / len(lst), 2) if lst else 0.0
        def peak(lst): return round(max(lst), 2) if lst else 0.0
        return {
            'cpu_mean_pct': mean(self._cpu),
            'cpu_peak_pct': peak(self._cpu),
            'ram_peak_mb':  peak(self._ram),
            'ram_mean_mb':  mean(self._ram),
            'temp_peak_c':  peak(self._temp),
        }


# =============================================================================
# ONNXRUNTIME SESSION
# =============================================================================

def create_ort_session(model_path: str, use_nnapi: bool = False):
    """
    Creates an onnxruntime session with the appropriate provider.

    CPU  : CPUExecutionProvider (FP32 or INT8)
    NNAPI: NnapiExecutionProvider -> offloads to the VIM4 NPU (INT8)
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print('ERRO: onnxruntime não encontrado.')
        print('Instale com: pip install onnxruntime')
        sys.exit(1)

    if use_nnapi:
        providers = ['NnapiExecutionProvider', 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4   # A73: 4 big cores

    try:
        session = ort.InferenceSession(model_path, sess_options=opts,
                                        providers=providers)
    except Exception as e:
        if use_nnapi:
            print(f'Aviso: NnapiExecutionProvider falhou ({e}). Usando CPU.')
            session = ort.InferenceSession(model_path, sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        else:
            raise

    active_providers = session.get_providers()
    print(f'  Providers ativos: {active_providers}')
    return session


def run_ort_batch(session, X_batch: np.ndarray) -> np.ndarray:
    """Runs ONNX inference for one batch. Returns the reconstruction."""
    input_name  = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    x = X_batch.astype(np.float32)
    return session.run([output_name], {input_name: x})[0]


def compute_reconstruction_errors(session, X: np.ndarray,
                                   batch_size: int = 1024) -> np.ndarray:
    """Per-sample MSE between the input and the ONNX reconstruction."""
    errors = []
    for i in range(0, len(X), batch_size):
        batch = X[i:i + batch_size].astype(np.float32)
        recon = run_ort_batch(session, batch)
        mse   = np.mean((batch - recon) ** 2, axis=1)
        errors.append(mse)
    return np.concatenate(errors)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_benign_chunked(data_dir: Path, features: list,
                         chunksize: int = 100_000) -> np.ndarray:
    benign_csvs = sorted(data_dir.glob('Benign*/*.csv'))
    if not benign_csvs:
        benign_csvs = sorted(data_dir.glob('*enign*/*.csv'))
    if not benign_csvs:
        raise FileNotFoundError(f'Nenhum CSV benigno em {data_dir}')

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
        raise ValueError('Nenhum dado benigno válido.')
    return np.concatenate(chunks, axis=0)


def index_attack_csvs(data_dir: Path) -> dict:
    attack_index: dict = {}
    for csv_path in sorted(data_dir.glob('*/*.csv')):
        folder = csv_path.parent.name
        if 'benign' in folder.lower():
            continue
        attack_index.setdefault(folder, []).append(csv_path)
    return attack_index


def load_attack_category(csv_paths: list, features: list,
                          max_samples: int = 200_000,
                          chunksize: int = 100_000) -> np.ndarray:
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
# LATENCY BENCHMARK
# =============================================================================

def measure_latency(session, X_bench: np.ndarray,
                    n_warmup: int = 100,
                    n_measure: int = 1000) -> dict:
    """Measures per-sample latency (batch=1)."""
    n_avail = len(X_bench)
    n_warmup  = min(n_warmup,  n_avail // 4)
    n_measure = min(n_measure, n_avail - n_warmup)

    print(f'  Aquecimento: {n_warmup} inferências...')
    for i in range(n_warmup):
        run_ort_batch(session, X_bench[i:i+1])

    print(f'  Medindo: {n_measure} inferências individuais...')
    times_ms = []
    for i in range(n_measure):
        idx = i % n_avail
        t0  = time.perf_counter()
        run_ort_batch(session, X_bench[idx:idx+1])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    ts = sorted(times_ms)
    mean_ms = sum(times_ms) / len(times_ms)
    return {
        'latency_mean_ms': round(mean_ms, 4),
        'latency_std_ms':  round(float(np.std(times_ms)), 4),
        'latency_p50_ms':  round(ts[len(ts) // 2], 4),
        'latency_p95_ms':  round(ts[int(len(ts) * 0.95)], 4),
        'latency_p99_ms':  round(ts[int(len(ts) * 0.99)], 4),
        'latency_min_ms':  round(ts[0], 4),
        'latency_max_ms':  round(ts[-1], 4),
        'throughput_fps':  round(1000.0 / mean_ms, 1),
        'n_warmup':        n_warmup,
        'n_measure':       n_measure,
    }


def measure_batch_latency(session, X_bench: np.ndarray,
                           batch_sizes: list = None) -> dict:
    """Throughput across batch sizes (batch-size sweep)."""
    if batch_sizes is None:
        batch_sizes = [1, 10, 100, 1000]
    results = {}
    for bs in batch_sizes:
        n_batches = min(200, len(X_bench) // max(bs, 1))
        if n_batches < 10:
            continue
        times_ms = []
        for i in range(n_batches):
            start = (i * bs) % len(X_bench)
            batch = X_bench[start:start + bs].astype(np.float32)
            t0    = time.perf_counter()
            run_ort_batch(session, batch)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = sum(times_ms) / len(times_ms)
        results[f'batch_{bs}'] = {
            'batch_size':            bs,
            'latency_batch_mean_ms': round(mean_ms, 4),
            'latency_per_sample_ms': round(mean_ms / bs, 5),
            'throughput_fps':        round(bs * 1000.0 / mean_ms, 1),
        }
        print(f'  Batch {bs:>5}: {mean_ms/bs:.5f} ms/amostra | '
              f'{bs*1000.0/mean_ms:>10.1f} fps')
    return results


# =============================================================================
# STREAMING EVALUATION
# =============================================================================

def evaluate_streaming(session, scaler,
                        X_benign_test: np.ndarray,
                        attack_index: dict,
                        features: list,
                        threshold: float,
                        max_samples_per_cat: int = 200_000) -> tuple:
    """Evaluates the detector without loading every attack into RAM."""
    print('  Calculando erros no conjunto benigno de teste...')
    X_test_sc     = np.clip(scaler.transform(X_benign_test), -1e4, 1e4).astype(np.float32)
    X_test_sc     = X_test_sc[np.isfinite(X_test_sc).all(axis=1)]
    errors_benign = compute_reconstruction_errors(session, X_test_sc)

    per_category      = {}
    all_attack_errors = []
    n_cats = len(attack_index)

    print(f'  Avaliando {n_cats} categorias de ataque (streaming)...')
    for idx, (cat_name, csv_paths) in enumerate(attack_index.items(), 1):
        print(f'  [{idx:2d}/{n_cats}] {cat_name}', end=' ', flush=True)

        X_cat_raw = load_attack_category(csv_paths, features, max_samples_per_cat)
        if len(X_cat_raw) == 0:
            print('— sem dados.')
            continue

        X_cat_sc = np.clip(scaler.transform(X_cat_raw), -1e4, 1e4).astype(np.float32)
        X_cat_sc = X_cat_sc[np.isfinite(X_cat_sc).all(axis=1)]
        if len(X_cat_sc) == 0:
            print('— sem dados válidos.')
            continue

        err_cat = compute_reconstruction_errors(session, X_cat_sc)
        zdr_cat = float((err_cat > threshold).mean())

        per_category[cat_name] = {
            'ZDR':      round(zdr_cat, 4),
            'n':        int(len(err_cat)),
            'mean_err': round(float(err_cat.mean()), 6),
        }
        all_attack_errors.append(err_cat)
        print(f'ZDR={zdr_cat*100:5.1f}%  n={len(err_cat):,}')
        del X_cat_raw, X_cat_sc, err_cat

    if not all_attack_errors:
        raise RuntimeError('Nenhuma categoria de ataque carregada.')

    err_attack = np.concatenate(all_attack_errors)
    y_true     = np.concatenate([np.zeros(len(errors_benign)),
                                  np.ones(len(err_attack))])
    y_scores   = np.concatenate([errors_benign, err_attack])
    y_pred     = (y_scores > threshold).astype(int)

    auc_roc = roc_auc_score(y_true, y_scores)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    recall  = recall_score(y_true, y_pred, zero_division=0)
    prec    = precision_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr_val  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    fpr_c, tpr_c, _ = roc_curve(y_true, y_scores)
    metrics = {
        'AUC_ROC':    round(float(auc_roc), 4),
        'F1_Score':   round(float(f1), 4),
        'ZDR_Recall': round(float(recall), 4),
        'FPR':        round(float(fpr_val), 4),
        'Precision':  round(float(prec), 4),
        'Accuracy':   round(float(accuracy), 4),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
        'threshold':  float(threshold),
        'per_category': per_category,
    }
    return metrics, (fpr_c, tpr_c)


# =============================================================================
# ENTRY POINT
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='S3 VAE — inferência VIM4 (ONNX + onnxruntime)')
    p.add_argument('--model',       required=True,
                   help='Caminho para s3_vae.onnx (ou s3_vae_int8.onnx)')
    p.add_argument('--scaler',      required=True,
                   help='Caminho para scaler.pkl')
    p.add_argument('--threshold',   required=True,
                   help='Caminho para threshold.json')
    p.add_argument('--data',        required=True,
                   help='Diretório raiz do CICIoT2023')
    p.add_argument('--output',      default='./s3_vim4_results.json')
    p.add_argument('--max-samples', type=int, default=200_000,
                   help='Amostras máx por categoria de ataque')
    p.add_argument('--n-warmup',    type=int, default=100)
    p.add_argument('--n-measure',   type=int, default=1000)
    p.add_argument('--threshold-method', choices=['percentile', 'kde'],
                   default='percentile',
                   help='Qual threshold do threshold.json usar (S3 salva ambos)')
    p.add_argument('--use-nnapi',   action='store_true',
                   help='Usar NNAPI ExecutionProvider (NPU do VIM4)')
    p.add_argument('--latency-only', action='store_true',
                   help='Só mede latência, sem avaliação completa')
    p.add_argument('--batch-sweep', action='store_true',
                   help='Mede throughput para batch {1,10,100,1000}')
    return p.parse_args()


def main():
    args = parse_args()

    print()
    print('=' * 65)
    print('  S3 — VAE  |  Khadas VIM4  |  ONNX + onnxruntime')
    print('=' * 65)

    # ── 1. Artifacts ──────────────────────────────────────────────────────
    print('\n[1/5] Carregando artefatos...')
    for p in [args.model, args.scaler, args.threshold]:
        if not Path(p).exists():
            print(f'ERRO: {p} não encontrado.')
            sys.exit(1)

    session    = create_ort_session(args.model, use_nnapi=args.use_nnapi)
    scaler     = joblib.load(args.scaler)
    model_size = os.path.getsize(args.model) / 1024

    with open(args.threshold) as fh:
        thr_data = json.load(fh)
    if args.threshold_method == 'kde' and 'threshold_kde' in thr_data:
        threshold = float(thr_data['threshold_kde'])
        print('  Usando threshold KDE adaptativo (Gond et al.)')
    else:
        threshold = float(thr_data.get('threshold_percentile',
                                       thr_data['threshold']))
    fpr_target = float(thr_data.get('fpr_target', 0.05))

    inp = session.get_inputs()[0]
    print(f'  Modelo    : {Path(args.model).name}  ({model_size:.1f} KB)')
    print(f'  Input     : {inp.name} {inp.shape}')
    print(f'  Threshold : {threshold:.6f}  (FPR alvo {fpr_target*100:.0f}%)')

    # ── 2. Data ───────────────────────────────────────────────────────────
    print('\n[2/5] Indexando CICIoT2023...')
    data_dir = Path(args.data)
    X_benign = load_benign_chunked(data_dir, FEATURES_39)
    np.random.seed(42)
    np.random.shuffle(X_benign)
    n_test    = int(len(X_benign) * 0.22)
    X_test    = X_benign[:n_test]
    X_test_sc = np.clip(scaler.transform(X_test), -1e4, 1e4).astype(np.float32)
    X_test_sc = X_test_sc[np.isfinite(X_test_sc).all(axis=1)]
    print(f'  Benigno teste: {len(X_test_sc):,} amostras')

    attack_index = index_attack_csvs(data_dir)
    print(f'  Categorias de ataque: {len(attack_index)}')

    # ── 3. Latency ────────────────────────────────────────────────────────
    print('\n[3/5] Benchmark de latência (batch=1)...')
    mon_lat = ResourceMonitor(0.05)
    mon_lat.start()
    lat = measure_latency(session, X_test_sc, args.n_warmup, args.n_measure)
    mon_lat.stop()
    res_lat = mon_lat.summary()

    print(f'\n  Latência média : {lat["latency_mean_ms"]:.4f} ms  ')
    print(f'  P50 / P95 / P99: {lat["latency_p50_ms"]:.4f} / '
          f'{lat["latency_p95_ms"]:.4f} / {lat["latency_p99_ms"]:.4f} ms')
    print(f'  Throughput     : {lat["throughput_fps"]:.1f} fps')
    print(f'  RAM pico       : {res_lat["ram_peak_mb"]:.1f} MB')
    print(f'  CPU pico       : {res_lat["cpu_peak_pct"]:.1f}%')
    print(f'  Temp pico      : {res_lat["temp_peak_c"]:.1f} °C')

    batch_results = {}
    if args.batch_sweep:
        print('\n  ── Batch Size Sweep ──')
        batch_results = measure_batch_latency(session, X_test_sc)

    if args.latency_only:
        final = {
            'solution': 'S3_VAE', 'mode': 'latency_only',
            'runtime': 'onnxruntime' + (' + NNAPI' if args.use_nnapi else ''),
            'model_size_kb': round(model_size, 1),
            'latency': lat, 'resources': res_lat, 'batch_sweep': batch_results,
        }
        _save(final, args.output)
        return

    # ── 4. Streaming evaluation ────────────────────────────────────────────
    print('\n[4/5] Avaliação streaming...')
    mon_eval = ResourceMonitor(0.1)
    mon_eval.start()
    t0 = time.perf_counter()

    metrics, (fpr_c, tpr_c) = evaluate_streaming(
        session, scaler, X_test, attack_index,
        FEATURES_39, threshold, args.max_samples
    )

    eval_time = time.perf_counter() - t0
    mon_eval.stop()
    res_eval = mon_eval.summary()

    # ── 5. Results ────────────────────────────────────────────────────────
    print(f'\n[5/5] Resultados finais...')
    print()
    print('=' * 65)
    print('  MÉTRICAS GLOBAIS — S3 VAE  (VIM4 / ONNX)')
    print('=' * 65)
    print(f"  AUC-ROC  : {metrics['AUC_ROC']*100:6.2f}%  (ref VAE: ~99.40%)")
    print(f"  F1-Score : {metrics['F1_Score']*100:6.2f}%  (ref: —)")
    print(f"  ZDR      : {metrics['ZDR_Recall']*100:6.2f}%  (ref VAE: ~97.6%)")
    print(f"  FPR      : {metrics['FPR']*100:6.2f}%")
    print(f"  Precision: {metrics['Precision']*100:6.2f}%")
    print('=' * 65)
    print(f"  RAM pico (eval): {res_eval['ram_peak_mb']:.1f} MB")
    print(f"  Tempo eval     : {eval_time:.1f}s")
    print(f"  Modelo ONNX    : {model_size:.1f} KB  (ref: ~50 KB)")
    print()

    sorted_cats = sorted(metrics['per_category'].items(),
                          key=lambda x: x[1]['ZDR'], reverse=True)
    print('  Top 10 ZDR por categoria:')
    for cat, info in sorted_cats[:10]:
        bar = '█' * int(info['ZDR'] * 25)
        print(f'  {cat:<35} {info["ZDR"]*100:5.1f}% {bar}')

    final = {
        'solution':        'S3_VAE',
        'reference_paper': 'Gond et al. (2025), TENCON — adaptado',
        'dataset':         'CICIoT2023',
        'runtime':         'onnxruntime' + (' + NNAPI' if args.use_nnapi else ''),
        'hardware':        'Khadas VIM4 (Cortex-A73 @ 2.2 GHz)',
        'model_size_kb':   round(model_size, 1),
        'detection_metrics': {k: v for k, v in metrics.items()
                               if k != 'per_category'},
        'per_category':      metrics['per_category'],
        'latency_batch1':    lat,
        'batch_sweep':       batch_results,
        'resources_latency': res_lat,
        'resources_inference': res_eval,
        'eval_time_s':       round(eval_time, 2),
        'reference_results': {
            'AUC_ROC': '~99.40% (VAE, Lee & Zhang)', 'F1_Score': '—',
            'ZDR': '~97.6% (VAE, Lee & Zhang)', 'latency_ms': None, 'model_kb': 50,
            'hardware': 'AMD Ryzen 9 5900',
        },
    }
    _save(final, args.output)


def _save(data: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(data, fh, indent=2)
    print(f'\nResultados salvos em: {path}')


if __name__ == '__main__':
    main()
