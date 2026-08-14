#!/usr/bin/env python3
"""
Gaussian Mixture Model (S6 in the paper): on-device training script for the Khadas VIM4
==========================================================================================
Measures peak training RAM and on-device training wall time.

Hyperparameters identical to the notebook (Lee & Zhang, 2025):
  n_components=5, covariance_type='full', reg_covar=1e-6,
  n_init=1, max_iter=200

Note: the `s7_` file prefix comes from the original experiment numbering and
is preserved so that the published code matches what was executed on the board.

Usage:
    python3 s7_vim4_training.py \
        --data  /path/to/ciciot2023 \
        --output results/s7_vim4_training.json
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
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

warnings.filterwarnings('ignore')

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

CFG = {
    'benign_test_ratio': 0.22,
    'val_ratio':         0.20,
    'n_components':      5,
    'covariance_type':   'full',
    'reg_covar':         1e-6,
    'n_init':            1,
    'max_iter':          200,
}


# =============================================================================
# RESOURCE MONITOR
# =============================================================================

class ResourceMonitor:
    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self._ram: list = []
        self._cpu: list = []
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)

    def _collect(self):
        pid = os.getpid()
        try:
            import psutil
            proc = psutil.Process(pid)
            use_psutil = True
        except ImportError:
            use_psutil = False

        while self._running:
            try:
                if use_psutil:
                    import psutil as ps
                    self._ram.append(proc.memory_info().rss / 1024 ** 2)
                    self._cpu.append(ps.cpu_percent(interval=None))
                else:
                    with open(f'/proc/{pid}/status') as fh:
                        for line in fh:
                            if line.startswith('VmRSS:'):
                                self._ram.append(int(line.split()[1]) / 1024)
                                break
                    self._cpu.append(0.0)
            except Exception:
                pass
            time.sleep(self.interval)

    def summary(self) -> dict:
        def safe_max(lst): return round(max(lst), 1) if lst else 0.0
        def safe_mean(lst): return round(sum(lst) / len(lst), 1) if lst else 0.0
        return {
            'ram_peak_mb':  safe_max(self._ram),
            'ram_mean_mb':  safe_mean(self._ram),
            'cpu_peak_pct': safe_max(self._cpu),
            'cpu_mean_pct': safe_mean(self._cpu),
        }


# =============================================================================
# DATA
# =============================================================================

def load_benign(data_dir: Path, chunksize: int = 100_000) -> np.ndarray:
    csvs = sorted(data_dir.glob('Benign*/*.csv'))
    if not csvs:
        csvs = sorted(data_dir.glob('*enign*/*.csv'))
    if not csvs:
        raise FileNotFoundError(f'Sem CSVs benignos em {data_dir}')
    print(f'  {len(csvs)} arquivo(s) benigno(s)')
    chunks = []
    for csv_path in csvs:
        for chunk in pd.read_csv(csv_path, usecols=FEATURES_39,
                                  chunksize=chunksize, low_memory=False):
            for c in FEATURES_39:
                if c in chunk.columns:
                    chunk[c] = pd.to_numeric(chunk[c], errors='coerce')
            avail = [c for c in FEATURES_39 if c in chunk.columns]
            chunk = chunk[avail].dropna()
            if len(chunk) > 0:
                arr = chunk.values.astype(np.float64)
                arr = arr[np.isfinite(arr).all(axis=1)]
                if len(arr) > 0:
                    chunks.append(arr)
    if not chunks:
        raise ValueError('Nenhum dado benigno válido.')
    X = np.concatenate(chunks, axis=0)
    print(f'  Total benigno: {len(X):,} amostras x {X.shape[1]} features')
    return X


def split_temporal(X: np.ndarray, test_ratio: float, val_ratio: float):
    n       = len(X)
    n_test  = int(n * test_ratio)
    n_rest  = n - n_test
    n_val   = int(n_rest * val_ratio)
    n_train = n_rest - n_val
    return X[:n_train], X[n_train:n_train + n_val], X[n_train + n_val:]


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='S7 Gaussian Mixture Model — Treino na VIM4')
    p.add_argument('--data',   required=True, help='Diretório raiz do CICIoT2023')
    p.add_argument('--output', default='results/s7_vim4_training.json')
    p.add_argument('--n-seeds', type=int, default=5,
                   help='Sementes para treinar (default 5, igual ao notebook)')
    return p.parse_args()


def main():
    args = parse_args()

    print(f'\n{"="*60}')
    print('  S7 Gaussian Mixture Model — Treino na Khadas VIM4')
    print(f'{"="*60}')
    print(f'  n_components   : {CFG["n_components"]}')
    print(f'  covariance_type: {CFG["covariance_type"]}')
    print(f'  Seeds          : {args.n_seeds}')

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print('\n[1/3] Carregando dados benignos...')
    X_benign = load_benign(Path(args.data))
    X_train, X_val, X_test = split_temporal(
        X_benign, CFG['benign_test_ratio'], CFG['val_ratio']
    )
    print(f'  Treino: {len(X_train):,}  Val: {len(X_val):,}  Teste: {len(X_test):,}')

    scaler = StandardScaler()
    # The GMM requires float64: the Cholesky fit is sensitive to numerical precision
    # and the ARM BLAS (OpenBLAS) is more prone to failing in float32 than
    # the MKL used in the reference training run (x86). See the "not positive
    # definite" error on ill-conditioned covariances in float32.
    X_train_sc = np.clip(scaler.fit_transform(X_train), -1e4, 1e4)

    # ── 2. Train seeds ────────────────────────────────────────────────────────
    seeds = [42, 43, 44, 45, 46][:args.n_seeds]
    print(f'\n[2/3] Treinando {len(seeds)} seed(s)...')

    all_results = []
    model_size_kb = None
    for seed in seeds:
        monitor = ResourceMonitor(interval=0.2)
        monitor.start()
        t0 = time.perf_counter()

        clf = GaussianMixture(n_components=CFG['n_components'],
                              covariance_type=CFG['covariance_type'],
                              reg_covar=CFG['reg_covar'], n_init=CFG['n_init'],
                              max_iter=CFG['max_iter'], random_state=seed)
        clf.fit(X_train_sc)

        train_time = time.perf_counter() - t0
        monitor.stop()
        res_mon = monitor.summary()

        if model_size_kb is None:
            tmp_path = Path(args.output).parent / f'_tmp_gmm_seed{seed}.joblib'
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(clf, tmp_path, compress=3)
            model_size_kb = os.path.getsize(tmp_path) / 1024
            tmp_path.unlink()

        all_results.append({
            'seed':         seed,
            'train_time_s': round(train_time, 4),
            'converged':    bool(clf.converged_),
            'n_iter':       int(clf.n_iter_),
            **res_mon,
        })
        print(f'  Seed {seed}: {train_time:.3f}s | '
              f'convergiu={clf.converged_}  n_iter={clf.n_iter_} | '
              f'RAM pico: {res_mon["ram_peak_mb"]:.0f} MB | '
              f'CPU: {res_mon["cpu_mean_pct"]:.0f}%')

    # ── 3. Results ────────────────────────────────────────────────────────────
    print(f'\n[3/3] Agregando resultados...')
    times = [r['train_time_s'] for r in all_results]
    rams  = [r['ram_peak_mb']  for r in all_results]

    summary = {
        'hardware':   'Khadas VIM4 (Cortex-A73 @ 2.2 GHz)',
        'framework':  'scikit-learn',
        'n_seeds':    len(seeds),
        'n_components': CFG['n_components'],
        'covariance_type': CFG['covariance_type'],
        'model_size_kb': round(model_size_kb, 1),
        'train_time_mean_s': round(float(np.mean(times)), 4),
        'train_time_std_s':  round(float(np.std(times)),  4),
        'ram_peak_mean_mb':  round(float(np.mean(rams)),  1),
        'ram_peak_max_mb':   round(float(max(rams)),      1),
        'per_seed':          all_results,
        'reference': {
            'train_time_s': 94.05,
            'model_size_kb': 96.2,
            'hardware':     'AMD Ryzen 9 5900',
        },
    }

    print(f'\n{"="*60}')
    print('  RESULTADO — Treino S7 GMM VIM4')
    print(f'{"="*60}')
    print(f'  Tempo médio  : {summary["train_time_mean_s"]:.2f}s  '
          f'± {summary["train_time_std_s"]:.2f}s  (ref: 94.05s)')
    print(f'  RAM pico     : {summary["ram_peak_max_mb"]:.0f} MB')
    print(f'  Modelo       : {model_size_kb:.1f} KB')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\n  Salvo em: {args.output}')


if __name__ == '__main__':
    main()
