#!/usr/bin/env python3
"""
S4 TinyML MLP Autoencoder: on-device training script for the Khadas VIM4
==============================================================================
Measures peak training RAM and on-device training wall time, including the
full preprocessing stage (StandardScaler + Pearson filter + PCA) fitted from
scratch, identical to the notebook.

Architecture (Rajput et al., 2025, adapted):
  Pipeline : 39 -> StandardScaler -> Pearson(rho>0.95) -> PCA(95% var) -> MLP-AE
  MLP-AE   : [n_pca -> 32 -> 16 -> 8 -> 16 -> 32 -> n_pca], Dropout=0.1
  Optimizer: AdamW, lr=1e-3, weight_decay=1e-5, grad_clip=1.0
  Batch=512, max_epochs=80, patience=10

Usage:
    python3 s4_vim4_training.py \
        --data  /path/to/ciciot2023 \
        --output results/s4_vim4_training.json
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
from sklearn.decomposition import PCA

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

CFG = {
    'benign_test_ratio': 0.22,
    'val_ratio':         0.20,
    'pearson_threshold': 0.95,
    'pca_variance':      0.95,
    'batch_size':        512,
    'hidden_dims':        (32, 16, 8),
    'dropout':            0.1,
    'max_epochs':         80,
    'patience':           10,
    'lr':                 1e-3,
    'weight_decay':       1e-5,
    'grad_clip':          1.0,
}


# =============================================================================
# RESOURCE MONITOR
# =============================================================================

class ResourceMonitor:
    def __init__(self, interval: float = 1.0):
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


def fit_pearson_mask(X_train_sc: np.ndarray, rho: float) -> np.ndarray:
    """Drops features with correlation |rho| > threshold (keeps the first occurrence)."""
    corr = np.corrcoef(X_train_sc.T)
    n_f  = corr.shape[0]
    to_remove = set()
    for i in range(n_f):
        for j in range(i + 1, n_f):
            if abs(corr[i, j]) > rho and j not in to_remove:
                to_remove.add(j)
    return np.array([i not in to_remove for i in range(n_f)])


# =============================================================================
# MODEL (identical to the notebook)
# =============================================================================

def build_model(n_pca: int, hidden_dims: tuple, dropout: float):
    import torch.nn as nn

    class TinyMLP_AE(nn.Module):
        def __init__(self, n_pca, hidden_dims, dropout):
            super().__init__()
            n_pca = int(n_pca)
            enc_layers, in_dim = [], n_pca
            for h in hidden_dims:
                enc_layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
                in_dim = h
            self.encoder = nn.Sequential(*enc_layers)

            dec_layers = []
            for h in reversed(hidden_dims[:-1]):
                dec_layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
                in_dim = h
            dec_layers.append(nn.Linear(in_dim, n_pca))
            self.decoder = nn.Sequential(*dec_layers)

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return TinyMLP_AE(n_pca, hidden_dims, dropout)


# =============================================================================
# TRAINING
# =============================================================================

def train(model, X_train: np.ndarray, X_val: np.ndarray,
          cfg: dict, device, monitor: ResourceMonitor) -> dict:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=cfg['batch_size'], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32)),
        batch_size=cfg['batch_size'] * 2, shuffle=False, num_workers=0
    )
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    criterion = nn.MSELoss()

    best_val   = float('inf')
    patience   = 0
    best_state = None
    history    = {'train_loss': [], 'val_loss': []}

    monitor.start()
    t_start = time.perf_counter()

    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        train_losses = []
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss  = criterion(recon, xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                val_losses.append(criterion(model(xb), xb).item())

        train_loss = float(np.mean(train_losses))
        val_loss   = float(np.mean(val_losses))
        history['train_loss'].append(round(train_loss, 6))
        history['val_loss'].append(round(val_loss, 6))

        if val_loss < best_val - 1e-6:
            best_val   = val_loss
            patience   = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f'  Época {epoch:3d}/{cfg["max_epochs"]}  '
                  f'train={train_loss:.6f}  val={val_loss:.6f}  '
                  f'patience={patience}')

        if patience >= cfg['patience']:
            print(f'  Early stopping na época {epoch}.')
            break

    train_time = time.perf_counter() - t_start
    monitor.stop()

    if best_state:
        model.load_state_dict(best_state)

    return {
        'train_time_s':  round(train_time, 2),
        'n_epochs':      len(history['val_loss']),
        'best_val_loss': round(best_val, 6),
        'history':       history,
    }


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='S4 TinyML MLP-AE — Treino na VIM4')
    p.add_argument('--data',   required=True, help='Diretório raiz do CICIoT2023')
    p.add_argument('--output', default='results/s4_vim4_training.json')
    p.add_argument('--n-seeds', type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()

    try:
        import torch
    except ImportError:
        print('ERRO: PyTorch não encontrado.')
        print('Instale: pip install torch --index-url https://download.pytorch.org/whl/cpu')
        sys.exit(1)

    device = torch.device('cpu')
    print(f'\n{"="*60}')
    print('  S4 TinyML MLP-AE — Treino na Khadas VIM4')
    print(f'{"="*60}')
    print(f'  PyTorch : {torch.__version__}')
    print(f'  Seeds   : {args.n_seeds}')

    # ── 1. Data + preprocessing (Pearson + PCA) ─────────────────────────────────
    print('\n[1/3] Carregando dados benignos...')
    X_benign = load_benign(Path(args.data))
    X_train_raw, X_val_raw, X_test_raw = split_temporal(
        X_benign, CFG['benign_test_ratio'], CFG['val_ratio']
    )
    print(f'  Treino: {len(X_train_raw):,}  Val: {len(X_val_raw):,}  '
          f'Teste: {len(X_test_raw):,}')

    print('\n  Ajustando StandardScaler...')
    scaler = StandardScaler()
    X_train_sc = np.clip(scaler.fit_transform(X_train_raw), -1e4, 1e4).astype(np.float32)
    X_val_sc   = np.clip(scaler.transform(X_val_raw),   -1e4, 1e4).astype(np.float32)

    print(f'  Calculando filtro de Pearson (ρ > {CFG["pearson_threshold"]})...')
    pearson_mask = fit_pearson_mask(X_train_sc, CFG['pearson_threshold'])
    n_kept = int(pearson_mask.sum())
    print(f'  Features mantidas: {n_kept}/39')

    X_train_pf = X_train_sc[:, pearson_mask]
    X_val_pf   = X_val_sc[:, pearson_mask]

    print(f'  Ajustando PCA (variância alvo {CFG["pca_variance"]*100:.0f}%)...')
    pca = PCA(n_components=CFG['pca_variance'], random_state=42)
    X_train_pca = pca.fit_transform(X_train_pf).astype(np.float32)
    X_val_pca   = pca.transform(X_val_pf).astype(np.float32)
    n_pca = int(pca.n_components_)
    print(f'  n_pca = {n_pca}  (variância explicada: '
          f'{pca.explained_variance_ratio_.sum()*100:.2f}%)')

    # ── 2. Train seeds ────────────────────────────────────────────────────────
    seeds = [42, 43, 44, 45, 46][:args.n_seeds]
    print(f'\n[2/3] Treinando {len(seeds)} seed(s)...')

    all_results = []
    n_params = None
    for seed in seeds:
        print(f'\n  ── Seed {seed} ──')
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = build_model(n_pca, CFG['hidden_dims'], CFG['dropout']).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Parâmetros: {n_params:,}  (~{n_params*4/1024:.1f} KB)')

        monitor = ResourceMonitor(interval=1.0)
        result  = train(model, X_train_pca, X_val_pca, CFG, device, monitor)
        res_mon = monitor.summary()

        all_results.append({
            'seed':          seed,
            'train_time_s':  result['train_time_s'],
            'n_epochs':      result['n_epochs'],
            'best_val_loss': result['best_val_loss'],
            **res_mon,
        })
        print(f'  Tempo: {result["train_time_s"]:.1f}s | '
              f'Épocas: {result["n_epochs"]} | '
              f'RAM pico: {res_mon["ram_peak_mb"]:.0f} MB | '
              f'CPU: {res_mon["cpu_mean_pct"]:.0f}%')

    # ── 3. Results ────────────────────────────────────────────────────────────
    print(f'\n[3/3] Agregando resultados...')
    times  = [r['train_time_s'] for r in all_results]
    rams   = [r['ram_peak_mb']  for r in all_results]
    epochs = [r['n_epochs']     for r in all_results]

    summary = {
        'hardware':   'Khadas VIM4 (Cortex-A73 @ 2.2 GHz)',
        'framework':  f'PyTorch {torch.__version__}',
        'n_seeds':    len(seeds),
        'n_features_pearson': n_kept,
        'n_pca':              n_pca,
        'pca_variance_expl':  round(float(pca.explained_variance_ratio_.sum()), 4),
        'train_time_mean_s':  round(float(np.mean(times)), 2),
        'train_time_std_s':   round(float(np.std(times)),  2),
        'ram_peak_mean_mb':   round(float(np.mean(rams)),  1),
        'ram_peak_max_mb':    round(float(max(rams)),      1),
        'epochs_mean':        round(float(np.mean(epochs)), 1),
        'n_params':           n_params,
        'per_seed':           all_results,
        'reference': {
            'train_time_s': 547.67,
            'n_epochs':     58,
            'hardware':     'Ryzen 9 5900 + CUDA',
        },
    }

    print(f'\n{"="*60}')
    print('  RESULTADO — Treino S4 TinyML VIM4')
    print(f'{"="*60}')
    print(f'  Tempo médio  : {summary["train_time_mean_s"]:.1f}s  '
          f'± {summary["train_time_std_s"]:.1f}s')
    print(f'  RAM pico     : {summary["ram_peak_max_mb"]:.0f} MB')
    print(f'  Épocas médias: {summary["epochs_mean"]:.1f}')
    print(f'  Pipeline     : 39 → Pearson({n_kept}) → PCA({n_pca})')
    print(f'  Parâmetros   : {n_params:,}')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\n  Salvo em: {args.output}')


if __name__ == '__main__':
    main()
