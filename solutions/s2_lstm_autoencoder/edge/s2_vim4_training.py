#!/usr/bin/env python3
"""
S2 LSTM Autoencoder: on-device training script for the Khadas VIM4
=======================================================================
Measures peak training RAM and on-device training wall time.

Architecture identical to the paper (Lee & Zhang, 2025):
  Encoder: LSTM(39 -> 64, Xavier-orthogonal init)
  Decoder: LSTM(64 -> 64) + Linear(64 -> 39)
  ~62.7k params, ~245 KB

VIM4 note: stride=1 produces ~685k windows -> ~1 GB of RAM for X_train_w alone.
Use --train-stride 5 or 10 to reduce it if needed.

Usage:
    python3 s2_vim4_training.py \
        --data  /path/to/ciciot2023 \
        --output results/s2_vim4_training.json \
        --train-stride 1   # identical to the paper (uses more RAM)
        --n-seeds 1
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
    'window_size':       10,
    'eval_stride':       10,
    'batch_size':        128,
    'n_features':        39,
    'hidden':            64,
    'max_epochs':        50,
    'patience':          10,
    'lr':                1e-3,
    'weight_decay':      1e-5,
    'grad_clip':         1.0,
    'seed':              42,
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
# DATA E JANELAS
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


def create_windows(X: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    N, F = X.shape
    n_windows = max(0, (N - window_size) // stride + 1)
    if n_windows == 0:
        return np.empty((0, window_size, F), dtype=np.float32)
    out = np.lib.stride_tricks.as_strided(
        X,
        shape=(n_windows, window_size, F),
        strides=(X.strides[0] * stride, X.strides[0], X.strides[1])
    ).copy()
    return out.astype(np.float32)


def split_temporal(X, test_ratio, val_ratio):
    n       = len(X)
    n_test  = int(n * test_ratio)
    n_rest  = n - n_test
    n_val   = int(n_rest * val_ratio)
    n_train = n_rest - n_val
    return X[:n_train], X[n_train:n_train + n_val], X[n_train + n_val:]


# =============================================================================
# MODEL (identical to the paper)
# =============================================================================

def init_xavier_orthogonal(module):
    import torch.nn as nn
    for name, param in module.named_parameters():
        if 'weight_ih' in name:
            nn.init.xavier_uniform_(param)
        elif 'weight_hh' in name:
            nn.init.orthogonal_(param)
        elif 'bias' in name:
            nn.init.zeros_(param)
        elif param.dim() >= 2:
            nn.init.xavier_uniform_(param)


def build_model(n_features: int = 39, hidden: int = 64):
    import torch
    import torch.nn as nn

    class PaperLSTMAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
            self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
            self.out     = nn.Linear(hidden, n_features)

        def forward(self, x):
            _, (h, c) = self.encoder(x)
            W = x.size(1)
            dec_input = h.permute(1, 0, 2).expand(-1, W, -1)
            dec_out, _ = self.decoder(dec_input)
            return self.out(dec_out)

    model = PaperLSTMAE()
    init_xavier_orthogonal(model)
    return model


# =============================================================================
# TRAINING
# =============================================================================

def train(model, X_train_w: np.ndarray, X_val_w: np.ndarray,
          cfg: dict, device, monitor: ResourceMonitor) -> dict:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_w, dtype=torch.float32)),
        batch_size=cfg['batch_size'], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val_w, dtype=torch.float32)),
        batch_size=cfg['batch_size'], shuffle=False, num_workers=0
    )
    optimizer = torch.optim.Adam(model.parameters(),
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
        total = 0.0
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()
            total += loss.item() * len(xb)
        train_loss = total / len(X_train_w)

        model.eval()
        total = 0.0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                total += criterion(model(xb), xb).item() * len(xb)
        val_loss = total / len(X_val_w)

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
    p = argparse.ArgumentParser(description='S2 LSTM-AE — Treino na VIM4')
    p.add_argument('--data',         required=True)
    p.add_argument('--output',       default='results/s2_vim4_training.json')
    p.add_argument('--train-stride', type=int, default=5,
                   help='Stride treino (paper=1; use 5-10 para economizar RAM na VIM4)')
    p.add_argument('--n-seeds',      type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()

    try:
        import torch
    except ImportError:
        print('ERRO: PyTorch não encontrado.')
        print('pip install torch --index-url https://download.pytorch.org/whl/cpu')
        sys.exit(1)

    device = torch.device('cpu')
    print(f'\n{"="*60}')
    print('  S2 LSTM-AE — Treino na Khadas VIM4')
    print(f'{"="*60}')
    print(f'  PyTorch      : {torch.__version__}')
    print(f'  Train stride : {args.train_stride} '
          f'(paper=1; janelas {"overlapping" if args.train_stride==1 else "sub-overlapping"})')

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print('\n[1/3] Carregando dados benignos...')
    X_benign = load_benign(Path(args.data))
    X_train_raw, X_val_raw, X_test_raw = split_temporal(
        X_benign, CFG['benign_test_ratio'], CFG['val_ratio']
    )
    print(f'  Treino: {len(X_train_raw):,}  Val: {len(X_val_raw):,}  '
          f'Teste: {len(X_test_raw):,}')

    scaler = StandardScaler()
    X_train_sc = np.clip(scaler.fit_transform(X_train_raw), -1e4, 1e4).astype(np.float32)
    X_val_sc   = np.clip(scaler.transform(X_val_raw),   -1e4, 1e4).astype(np.float32)

    W  = CFG['window_size']
    SE = CFG['eval_stride']
    ST = args.train_stride

    print(f'\n  Criando janelas treino (stride={ST})...')
    X_train_w = create_windows(X_train_sc, W, ST)
    ram_train_mb = X_train_w.nbytes / 1e6
    print(f'  X_train_w : {X_train_w.shape}  ({ram_train_mb:.0f} MB)')

    print(f'  Criando janelas validação (stride={SE})...')
    X_val_w = create_windows(X_val_sc, W, SE)
    print(f'  X_val_w   : {X_val_w.shape}')

    # ── 2. Train seeds ────────────────────────────────────────────────────────
    seeds = [42, 43, 44, 45, 46][:args.n_seeds]
    print(f'\n[2/3] Treinando {len(seeds)} seed(s)...')

    all_results = []
    n_params = None
    for seed in seeds:
        print(f'\n  ── Seed {seed} ──')
        torch.manual_seed(seed)
        np.random.seed(seed)

        model    = build_model(CFG['n_features'], CFG['hidden']).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Parâmetros: {n_params:,}  (~{n_params*4/1024:.0f} KB)')

        monitor = ResourceMonitor(interval=1.0)
        result  = train(model, X_train_w, X_val_w, CFG, device, monitor)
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
        'hardware':          'Khadas VIM4 (Cortex-A73 @ 2.2 GHz)',
        'framework':         f'PyTorch {torch.__version__}',
        'n_seeds':           len(seeds),
        'train_stride':      ST,
        'window_size':       W,
        'n_windows_train':   int(len(X_train_w)),
        'train_data_mb':     round(ram_train_mb, 1),
        'train_time_mean_s': round(float(np.mean(times)), 2),
        'train_time_std_s':  round(float(np.std(times)),  2),
        'ram_peak_mean_mb':  round(float(np.mean(rams)), 1),
        'ram_peak_max_mb':   round(float(max(rams)),     1),
        'epochs_mean':       round(float(np.mean(epochs)), 1),
        'n_params':          n_params,
        'per_seed':          all_results,
        'reference': {
            'train_time_s': 588.76,
            'train_stride': 1,
            'hardware':     'Ryzen 9 5900 + CUDA',
        },
    }

    print(f'\n{"="*60}')
    print('  RESULTADO — Treino S2 LSTM-AE VIM4')
    print(f'{"="*60}')
    print(f'  Tempo médio  : {summary["train_time_mean_s"]:.1f}s  '
          f'± {summary["train_time_std_s"]:.1f}s')
    print(f'  RAM pico     : {summary["ram_peak_max_mb"]:.0f} MB')
    print(f'  Épocas médias: {summary["epochs_mean"]:.1f}')
    print(f'  Janelas treino: {summary["n_windows_train"]:,}  '
          f'({summary["train_data_mb"]:.0f} MB)')
    print(f'  Parâmetros   : {n_params:,}')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\n  Salvo em: {args.output}')


if __name__ == '__main__':
    main()
