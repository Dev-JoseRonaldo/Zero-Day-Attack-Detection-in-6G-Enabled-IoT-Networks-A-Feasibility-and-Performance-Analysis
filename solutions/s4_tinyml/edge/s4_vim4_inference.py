#!/usr/bin/env python3
"""
S4 TinyML MLP Autoencoder: inference script for the Khadas VIM4 (PyTorch/ONNX)
====================================================================================
Reference : Rajput et al. (2025), adapted to zero-day (benign-only)
Dataset   : CICIoT2023 (39 features -> Pearson filter -> PCA -> n_pca components)
Protocol  : Zero-Day Level 1 (benign-only training)

Preprocessing pipeline (3 stages):
    raw (39 features)
      -> StandardScaler
      -> Pearson filter (drops features with mutual rho > 0.95)
      -> PCA (95% of the variance)
      -> MLP-AE ONNX [n_pca -> 32 -> 16 -> 8 -> 16 -> 32 -> n_pca]

Runtime: onnxruntime
  - FP32: CPUExecutionProvider
  - INT8: NnapiExecutionProvider -> VIM4 NPU

Usage:
    # FP32 / CPU
    python3 s4_vim4_inference.py \
        --model     ../artifacts/s4_ae_fp32.onnx \
        --scaler    ../artifacts/scaler.pkl \
        --mask      ../artifacts/pearson_mask.npy \
        --pca       ../artifacts/pca.pkl \
        --threshold ../artifacts/threshold.json \
        --data      /path/to/CICIoT2023/

    # INT8 / NPU
    python3 s4_vim4_inference.py \
        --model ../artifacts/s4_ae_int8.onnx ... --use-nnapi

    # Latency only
    python3 s4_vim4_inference.py ... --latency-only

Reference results:
    Rajput et al. (supervised, CICIDS-2017): Accuracy 97.39%, TPR 100%
    This version: unsupervised zero-day paradigm (adaptation)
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

FEATURES_39 = [
    'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate',
    'fin_flag_number', 'syn_flag_number', 'rst_flag_number',
    'psh_flag_number', 'ack_flag_number', 'ece_flag_number',
    'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 'rst_count',
    'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC',
    'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv',
    'LLC', 'Tot sum', 'Min', 'Max', 'AVG', 'Std',
    'Tot size', 'IAT', 'Number', 'Variance'
]


# =============================================================================
# RESOURCE MONITORING
# =============================================================================

class ResourceMonitor:
    def __init__(self, sample_interval: float = 0.1):
        self.interval = sample_interval
        self._cpu: list = []
        self._ram: list = []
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
# PREPROCESSING (3 STAGES)
# =============================================================================

def preprocess(X_raw: np.ndarray,
               scaler,
               pearson_mask: np.ndarray,
               pca) -> np.ndarray:
    """
    Full pipeline: raw(39) -> StandardScaler -> Pearson filter -> PCA.

    Args:
        X_raw        : array (N, 39) float32, the raw data
        scaler       : StandardScaler fitted on the benign training set
        pearson_mask : boolean (39,); True = feature kept
        pca          : PCA fitted on the benign training set (post-Pearson)

    Returns:
        array (N, n_pca) float32, PCA space ready for the model
    """
    X_sc  = np.clip(scaler.transform(X_raw), -1e4, 1e4).astype(np.float32)
    X_p   = X_sc[:, pearson_mask]
    X_pca = pca.transform(X_p).astype(np.float32)
    return X_pca


def measure_preprocess_latency(scaler, pearson_mask, pca,
                                X_raw_bench: np.ndarray,
                                n_warmup: int = 50,
                                n_measure: int = 500) -> dict:
    """
    Times the Python preprocessing separately from the ONNX model.
    This matters for S4, where preprocessing is the bottleneck.
    """
    n_avail   = len(X_raw_bench)
    n_warmup  = min(n_warmup,  n_avail // 4)
    n_measure = min(n_measure, n_avail - n_warmup)

    print(f'  Preproc aquecimento: {n_warmup}...')
    for i in range(n_warmup):
        preprocess(X_raw_bench[i:i+1], scaler, pearson_mask, pca)

    print(f'  Preproc medição: {n_measure}...')
    times_ms = []
    for i in range(n_measure):
        idx = i % n_avail
        t0  = time.perf_counter()
        preprocess(X_raw_bench[idx:idx+1], scaler, pearson_mask, pca)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    ts = sorted(times_ms)
    mean_ms = sum(times_ms) / len(times_ms)
    return {
        'preproc_mean_ms': round(mean_ms, 5),
        'preproc_p95_ms':  round(ts[int(len(ts) * 0.95)], 5),
        'n_measure':       n_measure,
    }


# =============================================================================
# ONNXRUNTIME SESSION
# =============================================================================

def create_ort_session(model_path: str, use_nnapi: bool = False):
    try:
        import onnxruntime as ort
    except ImportError:
        print('ERRO: onnxruntime não encontrado. pip install onnxruntime')
        sys.exit(1)

    providers = (['NnapiExecutionProvider', 'CPUExecutionProvider']
                 if use_nnapi else ['CPUExecutionProvider'])

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4

    try:
        session = ort.InferenceSession(model_path, sess_options=opts,
                                        providers=providers)
    except Exception as e:
        if use_nnapi:
            print(f'Aviso: NNAPI falhou ({e}). Usando CPU.')
            session = ort.InferenceSession(model_path, sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        else:
            raise

    print(f'  Providers ativos: {session.get_providers()}')
    return session


def run_ort_batch(session, X_pca: np.ndarray) -> np.ndarray:
    """ONNX inference. X_pca shape: (batch, n_pca)."""
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    return session.run([out_name], {inp_name: X_pca.astype(np.float32)})[0]


def compute_reconstruction_errors(session, X_pca: np.ndarray,
                                   batch_size: int = 1024) -> np.ndarray:
    """Per-sample MSE in PCA space."""
    errors = []
    for i in range(0, len(X_pca), batch_size):
        batch = X_pca[i:i + batch_size].astype(np.float32)
        recon = run_ort_batch(session, batch)
        mse   = np.mean((batch - recon) ** 2, axis=1)
        errors.append(mse)
    return np.concatenate(errors) if errors else np.array([])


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

def measure_latency(session, scaler, pearson_mask, pca,
                    X_raw_bench: np.ndarray,
                    n_warmup: int = 100,
                    n_measure: int = 1000) -> dict:
    """
    Measures total per-sample latency: preprocessing + ONNX inference.
    Both terms are reported separately for a detailed breakdown.
    """
    n_avail   = len(X_raw_bench)
    n_warmup  = min(n_warmup,  n_avail // 4)
    n_measure = min(n_measure, n_avail - n_warmup)

    # Precomputes the PCA of the benchmark set so the model can be timed in isolation
    X_pca_bench = preprocess(X_raw_bench, scaler, pearson_mask, pca)

    # --- Preprocessing latency ---
    print(f'  Aquecimento preprocess: {n_warmup}...')
    for i in range(n_warmup):
        preprocess(X_raw_bench[i:i+1], scaler, pearson_mask, pca)

    print(f'  Medindo preprocess: {n_measure}...')
    times_preproc = []
    for i in range(n_measure):
        idx = i % n_avail
        t0  = time.perf_counter()
        preprocess(X_raw_bench[idx:idx+1], scaler, pearson_mask, pca)
        times_preproc.append((time.perf_counter() - t0) * 1000.0)

    # --- ONNX model latency ---
    print(f'  Aquecimento modelo: {n_warmup}...')
    for i in range(n_warmup):
        run_ort_batch(session, X_pca_bench[i:i+1])

    print(f'  Medindo modelo ONNX: {n_measure}...')
    times_model = []
    for i in range(n_measure):
        idx = i % n_avail
        t0  = time.perf_counter()
        run_ort_batch(session, X_pca_bench[idx:idx+1])
        times_model.append((time.perf_counter() - t0) * 1000.0)

    # --- Total latency (preprocessing + model) ---
    mean_preproc = sum(times_preproc) / len(times_preproc)
    mean_model   = sum(times_model)   / len(times_model)
    mean_total   = mean_preproc + mean_model

    ts_m = sorted(times_model)
    return {
        'latency_preproc_mean_ms': round(mean_preproc, 5),
        'latency_model_mean_ms':   round(mean_model, 4),
        'latency_total_mean_ms':   round(mean_total, 4),
        'latency_model_p50_ms':    round(ts_m[len(ts_m) // 2], 4),
        'latency_model_p95_ms':    round(ts_m[int(len(ts_m) * 0.95)], 4),
        'latency_model_p99_ms':    round(ts_m[int(len(ts_m) * 0.99)], 4),
        'throughput_fps':          round(1000.0 / mean_total, 1),
        'n_pca':                   int(X_pca_bench.shape[1]),
        'n_warmup':                n_warmup,
        'n_measure':               n_measure,
    }


# =============================================================================
# STREAMING EVALUATION
# =============================================================================

def evaluate_streaming(session, scaler, pearson_mask, pca,
                        X_benign_test: np.ndarray,
                        attack_index: dict,
                        features: list,
                        threshold: float,
                        max_samples_per_cat: int = 200_000) -> tuple:
    """Evaluates S4 TinyML without loading every attack into RAM."""
    print('  Calculando erros no conjunto benigno de teste...')
    X_test_pca = preprocess(X_benign_test, scaler, pearson_mask, pca)
    X_test_pca = X_test_pca[np.isfinite(X_test_pca).all(axis=1)]
    errors_benign = compute_reconstruction_errors(session, X_test_pca)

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

        X_cat_pca = preprocess(X_cat_raw, scaler, pearson_mask, pca)
        X_cat_pca = X_cat_pca[np.isfinite(X_cat_pca).all(axis=1)]
        if len(X_cat_pca) == 0:
            print('— sem dados válidos após preprocess.')
            del X_cat_raw
            continue

        err_cat = compute_reconstruction_errors(session, X_cat_pca)
        zdr_cat = float((err_cat > threshold).mean())

        per_category[cat_name] = {
            'ZDR':      round(zdr_cat, 4),
            'n':        int(len(err_cat)),
            'mean_err': round(float(err_cat.mean()), 6),
        }
        all_attack_errors.append(err_cat)
        print(f'ZDR={zdr_cat*100:5.1f}%  n={len(err_cat):,}')
        del X_cat_raw, X_cat_pca, err_cat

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
        description='S4 TinyML MLP-AE — inferência VIM4 (ONNX + onnxruntime)')
    p.add_argument('--model',        required=True,
                   help='Caminho para s4_ae_fp32.onnx ou s4_ae_int8.onnx')
    p.add_argument('--scaler',       required=True)
    p.add_argument('--mask',         required=True,
                   help='Caminho para pearson_mask.npy')
    p.add_argument('--pca',          required=True,
                   help='Caminho para pca.pkl')
    p.add_argument('--threshold',    required=True)
    p.add_argument('--data',         required=True)
    p.add_argument('--output',       default='./s4_vim4_results.json')
    p.add_argument('--max-samples',  type=int, default=200_000)
    p.add_argument('--n-warmup',     type=int, default=100)
    p.add_argument('--n-measure',    type=int, default=1000)
    p.add_argument('--use-nnapi',    action='store_true',
                   help='Usar NnapiExecutionProvider (NPU VIM4, INT8)')
    p.add_argument('--latency-only', action='store_true')
    p.add_argument('--batch-sweep',  action='store_true')
    return p.parse_args()


def main():
    args = parse_args()

    print()
    print('=' * 68)
    print('  S4 — TinyML MLP-AE  |  Khadas VIM4  |  ONNX + onnxruntime')
    print('=' * 68)

    # ── 1. Artifacts ──────────────────────────────────────────────────────
    print('\n[1/5] Carregando artefatos...')
    for p in [args.model, args.scaler, args.mask, args.pca, args.threshold]:
        if not Path(p).exists():
            print(f'ERRO: {p} não encontrado.')
            sys.exit(1)

    session      = create_ort_session(args.model, use_nnapi=args.use_nnapi)
    scaler       = joblib.load(args.scaler)
    pearson_mask = np.load(args.mask)
    pca          = joblib.load(args.pca)
    model_size   = os.path.getsize(args.model) / 1024

    with open(args.threshold) as fh:
        thr_data = json.load(fh)
    threshold  = float(thr_data['threshold'])
    fpr_target = float(thr_data.get('fpr_target', 0.05))

    n_features_kept = int(pearson_mask.sum())
    n_pca           = int(pca.n_components_)
    inp = session.get_inputs()[0]

    print(f'  Modelo       : {Path(args.model).name}  ({model_size:.1f} KB)')
    print(f'  Input ONNX   : {inp.name} {inp.shape}')
    print(f'  Pipeline     : 39 → Pearson({n_features_kept}) → PCA({n_pca})')
    print(f'  Threshold    : {threshold:.6f}  (FPR alvo {fpr_target*100:.0f}%)')

    # ── 2. Data ───────────────────────────────────────────────────────────
    print('\n[2/5] Indexando CICIoT2023...')
    data_dir = Path(args.data)
    X_benign = load_benign_chunked(data_dir, FEATURES_39)
    np.random.seed(42)
    np.random.shuffle(X_benign)
    n_test = int(len(X_benign) * 0.22)
    X_test = X_benign[:n_test]
    print(f'  Benigno teste: {len(X_test):,} amostras')

    attack_index = index_attack_csvs(data_dir)
    print(f'  Categorias de ataque: {len(attack_index)}')

    # ── 3. Latency ────────────────────────────────────────────────────────
    print('\n[3/5] Benchmark de latência...')
    mon_lat = ResourceMonitor(0.05)
    mon_lat.start()
    lat = measure_latency(session, scaler, pearson_mask, pca,
                          X_test, args.n_warmup, args.n_measure)
    mon_lat.stop()
    res_lat = mon_lat.summary()

    print(f'\n  Pré-processamento  : {lat["latency_preproc_mean_ms"]:.5f} ms/amostra')
    print(f'  Modelo ONNX        : {lat["latency_model_mean_ms"]:.4f} ms/amostra')
    print(f'  Total (preproc+inf): {lat["latency_total_mean_ms"]:.4f} ms/amostra')
    print(f'  P95 modelo         : {lat["latency_model_p95_ms"]:.4f} ms')
    print(f'  Throughput total   : {lat["throughput_fps"]:.1f} fps')
    print(f'  RAM pico           : {res_lat["ram_peak_mb"]:.1f} MB')
    print(f'  Temp pico          : {res_lat["temp_peak_c"]:.1f} °C')
    print(f'  n_pca              : {lat["n_pca"]}')

    batch_results = {}
    if args.batch_sweep:
        print('\n  ── Batch Size Sweep (pré-computado no espaço PCA) ──')
        X_pca_bench = preprocess(X_test, scaler, pearson_mask, pca)
        for bs in [1, 10, 100, 1000]:
            n_b = min(200, len(X_pca_bench) // max(bs, 1))
            if n_b < 10:
                continue
            times_ms = []
            for i in range(n_b):
                batch = X_pca_bench[(i * bs) % len(X_pca_bench):
                                     (i * bs) % len(X_pca_bench) + bs].astype(np.float32)
                t0 = time.perf_counter()
                run_ort_batch(session, batch)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = sum(times_ms) / len(times_ms)
            batch_results[f'batch_{bs}'] = {
                'batch_size':    bs,
                'latency_ms':    round(mean_ms, 4),
                'per_sample_ms': round(mean_ms / bs, 5),
                'throughput_fps': round(bs * 1000.0 / mean_ms, 1),
            }
            print(f'  Batch {bs:>5}: {mean_ms/bs:.5f} ms/amostra | '
                  f'{bs*1000.0/mean_ms:>10.1f} fps')

    if args.latency_only:
        final = {
            'solution': 'S4_TinyML', 'mode': 'latency_only',
            'runtime': 'onnxruntime' + (' + NNAPI' if args.use_nnapi else ''),
            'pipeline': f'39→Pearson({n_features_kept})→PCA({n_pca})→ONNX',
            'model_size_kb': round(model_size, 1),
            'latency': lat, 'resources': res_lat, 'batch_sweep': batch_results,
        }
        _save(final, args.output)
        return

    # ── 4. Streaming evaluation ────────────────────────────────────────────
    print('\n[4/5] Avaliação streaming (com preprocess completo)...')
    mon_eval = ResourceMonitor(0.1)
    mon_eval.start()
    t0 = time.perf_counter()

    metrics, (fpr_c, tpr_c) = evaluate_streaming(
        session, scaler, pearson_mask, pca, X_test,
        attack_index, FEATURES_39, threshold, args.max_samples
    )

    eval_time = time.perf_counter() - t0
    mon_eval.stop()
    res_eval = mon_eval.summary()

    # ── 5. Results ────────────────────────────────────────────────────────
    print(f'\n[5/5] Resultados finais...')
    print()
    print('=' * 68)
    print('  MÉTRICAS GLOBAIS — S4 TinyML MLP-AE  (VIM4 / ONNX)')
    print('=' * 68)
    print(f"  AUC-ROC  : {metrics['AUC_ROC']*100:6.2f}%")
    print(f"  F1-Score : {metrics['F1_Score']*100:6.2f}%")
    print(f"  ZDR      : {metrics['ZDR_Recall']*100:6.2f}%")
    print(f"  FPR      : {metrics['FPR']*100:6.2f}%")
    print(f"  Precision: {metrics['Precision']*100:6.2f}%")
    print('=' * 68)
    print(f"  Pipeline       : 39→Pearson({n_features_kept})→PCA({n_pca})→ONNX")
    print(f"  Modelo ONNX    : {model_size:.1f} KB")
    print(f"  Latência total : {lat['latency_total_mean_ms']:.4f} ms/amostra")
    print(f"  RAM pico eval  : {res_eval['ram_peak_mb']:.1f} MB")
    print(f"  Tempo eval     : {eval_time:.1f}s")
    print()

    sorted_cats = sorted(metrics['per_category'].items(),
                          key=lambda x: x[1]['ZDR'], reverse=True)
    print('  Top 10 ZDR por categoria:')
    for cat, info in sorted_cats[:10]:
        bar = '█' * int(info['ZDR'] * 25)
        print(f'  {cat:<35} {info["ZDR"]*100:5.1f}% {bar}')

    final = {
        'solution':        'S4_TinyML_MLP_AE',
        'reference_paper': 'Rajput et al. (2025) — adaptado para zero-day',
        'dataset':         'CICIoT2023',
        'runtime':         'onnxruntime' + (' + NNAPI' if args.use_nnapi else ''),
        'hardware':        'Khadas VIM4 (Cortex-A73 @ 2.2 GHz)',
        'pipeline': {
            'n_features_raw':    39,
            'n_features_pearson': n_features_kept,
            'n_pca':              n_pca,
            'model_arch':        f'[{n_pca}→32→16→8→16→32→{n_pca}]',
        },
        'model_size_kb':   round(model_size, 1),
        'detection_metrics': {k: v for k, v in metrics.items()
                               if k != 'per_category'},
        'per_category':      metrics['per_category'],
        'latency':           lat,
        'batch_sweep':       batch_results,
        'resources_latency': res_lat,
        'resources_inference': res_eval,
        'eval_time_s':       round(eval_time, 2),
        'reference_results': {
            'note': 'Rajput et al. supervisionado CICIDS-2017 — não comparável diretamente',
            'original_accuracy': '97.39%',
            'original_tpr':      '100%',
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
