#!/usr/bin/env python3
"""
S3 Variational Autoencoder (VAE): on-device training script for the Khadas VIM4
====================================================================================
Measures peak training RAM and on-device training wall time.

Architecture identical to the notebook (Gond et al., 2025, adapted):
  Encoder : [39 -> 64 -> 32] BatchNorm + ReLU + Dropout(0.3)
  Latent  : mu/logvar (16D), reparameterization trick
  Decoder : [16 -> 32 -> 64 -> 39]
  Loss    : MSE + beta_kl * KL  (beta_kl=0.1)
  Mixup   : alpha=0.2, prob=0.5 per batch

Usage:
    python3 s3_vim4_training.py \
        --data  /path/to/ciciot2023 \
        --output results/s3_vim4_training.json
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
    'batch_size':        256,
    'n_features':        39,
    'hidden_dim':         64,
    'enc_dim':            32,
    'latent_dim':         16,
    'dropout':            0.3,
    'beta_kl':            0.1,
    'mixup_alpha':        0.2,
    'mixup_prob':         0.5,
    'max_epochs':         50,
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
    n      = len(X)
    n_test = int(n * test_ratio)
    n_rest = n - n_test
    n_val  = int(n_rest * val_ratio)
    n_train = n_rest - n_val
    X_train = X[:n_train]
    X_val   = X[n_train:n_train + n_val]
    X_test  = X[n_train + n_val:]
    return X_train, X_val, X_test


# =============================================================================
# MODEL (identical to the notebook)
# =============================================================================

def build_model(cfg: dict):
    import torch
    import torch.nn as nn

    class VAE(nn.Module):
        def __init__(self, n_features, hidden_dim, enc_dim, latent_dim, dropout):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(n_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, enc_dim),
                nn.BatchNorm1d(enc_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.fc_mu     = nn.Linear(enc_dim, latent_dim)
            self.fc_logvar = nn.Linear(enc_dim, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, enc_dim),
                nn.BatchNorm1d(enc_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(enc_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_features),
            )

        def encode(self, x):
            h = self.encoder(x)
            return self.fc_mu(h), self.fc_logvar(h)

        def reparameterize(self, mu, logvar):
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std

        def decode(self, z):
            return self.decoder(z)

        def forward(self, x):
            mu, logvar = self.encode(x)
            z = self.reparameterize(mu, logvar) if self.training else mu
            recon = self.decode(z)
            return recon, mu, logvar

    return VAE(cfg['n_features'], cfg['hidden_dim'], cfg['enc_dim'],
               cfg['latent_dim'], cfg['dropout'])


def vae_loss(x, recon, mu, logvar, beta):
    import torch
    rec = torch.mean((x - recon) ** 2)
    kl  = torch.mean(-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    return rec + beta * kl, rec, kl


def mixup_batch(x, alpha: float):
    import torch
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx]


# =============================================================================
# TRAINING
# =============================================================================

def train(model, X_train: np.ndarray, X_val: np.ndarray,
          cfg: dict, device, monitor: ResourceMonitor) -> dict:
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    def to_loader(X, shuffle):
        t = torch.from_numpy(X).float()
        return DataLoader(TensorDataset(t), batch_size=cfg['batch_size'],
                          shuffle=shuffle, num_workers=0, drop_last=shuffle)

    train_loader = to_loader(X_train, shuffle=True)
    val_loader   = to_loader(X_val,   shuffle=False)
    optimizer    = torch.optim.Adam(model.parameters(),
                                    lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    beta = cfg['beta_kl']

    best_val  = float('inf')
    patience  = 0
    history   = {'train_loss': [], 'val_loss': []}
    best_state = None

    monitor.start()
    t_start = time.perf_counter()

    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        train_sum, n_train = 0.0, 0
        for (xb,) in train_loader:
            xb = xb.to(device)
            if np.random.rand() < cfg['mixup_prob']:
                xb = mixup_batch(xb, cfg['mixup_alpha'])
            optimizer.zero_grad()
            recon, mu, logvar = model(xb)
            loss, _, _ = vae_loss(xb, recon, mu, logvar, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()
            train_sum += loss.item() * len(xb)
            n_train += len(xb)
        train_loss = train_sum / max(n_train, 1)

        model.eval()
        val_sum, n_val = 0.0, 0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                recon, mu, logvar = model(xb)
                loss, _, _ = vae_loss(xb, recon, mu, logvar, beta)
                val_sum += loss.item() * len(xb)
                n_val += len(xb)
        val_loss = val_sum / max(n_val, 1)

        history['train_loss'].append(round(float(train_loss), 6))
        history['val_loss'].append(round(float(val_loss), 6))

        if val_loss < best_val - 1e-6:
            best_val   = val_loss
            patience   = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if epoch % 5 == 0 or epoch == 1:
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
    p = argparse.ArgumentParser(description='S3 VAE — Treino na VIM4')
    p.add_argument('--data',   required=True, help='Diretório raiz do CICIoT2023')
    p.add_argument('--output', default='results/s3_vim4_training.json')
    p.add_argument('--n-seeds', type=int, default=1,
                   help='Sementes para treinar (1=seed 42 apenas, 5=todas do paper)')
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
    print('  S3 VAE — Treino na Khadas VIM4')
    print(f'{"="*60}')
    print(f'  PyTorch : {torch.__version__}')
    print(f'  Device  : {device}')
    print(f'  Seeds   : {args.n_seeds}')

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print('\n[1/3] Carregando dados benignos...')
    data_dir = Path(args.data)
    X_benign = load_benign(data_dir)
    X_train, X_val, X_test = split_temporal(
        X_benign, CFG['benign_test_ratio'], CFG['val_ratio']
    )
    print(f'  Treino: {len(X_train):,}  Val: {len(X_val):,}  Teste: {len(X_test):,}')

    scaler = StandardScaler()
    X_train_sc = np.clip(scaler.fit_transform(X_train), -1e4, 1e4).astype(np.float32)
    X_val_sc   = np.clip(scaler.transform(X_val),   -1e4, 1e4).astype(np.float32)

    # ── 2. Train seeds ────────────────────────────────────────────────────────
    seeds = [42, 43, 44, 45, 46][:args.n_seeds]
    print(f'\n[2/3] Treinando {len(seeds)} seed(s)...')

    all_results = []
    n_params = None
    for seed in seeds:
        print(f'\n  ── Seed {seed} ──')
        torch.manual_seed(seed)
        np.random.seed(seed)

        model   = build_model(CFG).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Parâmetros: {n_params:,}')

        monitor = ResourceMonitor(interval=1.0)
        result  = train(model, X_train_sc, X_val_sc, CFG, device, monitor)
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
        'train_time_mean_s':  round(float(np.mean(times)), 2),
        'train_time_std_s':   round(float(np.std(times)),  2),
        'ram_peak_mean_mb':   round(float(np.mean(rams)),  1),
        'ram_peak_max_mb':    round(float(max(rams)),      1),
        'epochs_mean':        round(float(np.mean(epochs)), 1),
        'n_params':           n_params,
        'per_seed':           all_results,
        'reference': {
            'train_time_s': 307.09,
            'n_epochs':     18,
            'hardware':     'Ryzen 9 5900 + CUDA',
        },
    }

    print(f'\n{"="*60}')
    print('  RESULTADO — Treino VIM4')
    print(f'{"="*60}')
    print(f'  Tempo médio  : {summary["train_time_mean_s"]:.1f}s  '
          f'± {summary["train_time_std_s"]:.1f}s')
    print(f'  RAM pico     : {summary["ram_peak_max_mb"]:.0f} MB')
    print(f'  Épocas médias: {summary["epochs_mean"]:.1f}')
    print(f'  Parâmetros   : {n_params:,}')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\n  Salvo em: {args.output}')


if __name__ == '__main__':
    main()
