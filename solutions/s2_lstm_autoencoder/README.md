# S2 LSTM Autoencoder

The same reconstruction idea applied to sequences rather than single flows.
Two LSTM layers encode a window of `W=10` consecutive flows and rebuild it; the
score is the MSE over the whole window. The recurrent structure is what lets it
model temporal dynamics that a per-flow model cannot see.

That pays off exactly where order matters. On dictionary brute force it reaches
60.0% ZDR against 30.0% for the plain autoencoder, the single largest
per-category gain in the study, and it leads on reconnaissance too. The cost is
steep: 3.2 hours to train on the VIM4, 10.3x the cloud time, which drops it to
fifth place in the IVI despite the best raw ZDR.

## Configuration

| | |
|---|---|
| Encoder | `LSTM(39 -> 64)`, Xavier-orthogonal init |
| Decoder | `LSTM(64 -> 64)` + `Linear(64 -> 39)` |
| Parameters | 62 695 |
| Window | `W=10`, training stride 1, evaluation stride 10 (non-overlapping) |
| Score | MSE over the whole `(W, F)` window |
| Optimizer | Adam, lr 1e-3, weight decay 1e-5, grad clip 1.0 |
| Training | batch 128, max 50 epochs, early stopping patience 10 |

Hyperparameters are taken from the reference study rather than tuned here, so
that differences between solutions reflect architecture and not search effort.

## Measured results

| Metric | Value | Source |
|---|---|---|
| AUC-ROC | 99.50% ± 0.01 | cloud, 5 seeds |
| ZDR @ 1% FPR | 97.85% ± 0.01 | cloud, 5 seeds |
| F1 | 98.91% | cloud, 5 seeds |
| Effective FPR | 1.38% | cloud, 5 seeds |
| Training (cloud) | 1,114 s | Colab, mean of 5 seeds |
| Training (VIM4) | 11,449 s (10.3x) | board, 1 seed(s) |
| Peak RAM (training) | 1,417 MB | board |
| Training energy | 15.584 Wh | E = 4.9 W × t |
| Latency | 0.034 ms/flow | board, batch 1 |
| Throughput | 29,255 flows/s | board |
| Avg CPU | 87% | board |
| Peak RAM (inference) | 927 MB | board, whole pipeline |
| Peak temperature | 57.3 °C | board |

Regenerate every published table with `python3 tools/make_tables.py` from the
repository root.

## Running inference

```bash
cd solutions/s2_lstm_autoencoder/edge
python3 s2_vim4_inference.py \
    --model     ../artifacts/s2_lstm_ae.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/
```

Add `--latency-only` to skip the full evaluation, or `--batch-sweep` to also
measure the throughput curve across batch sizes. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md) for the full option
list and for on-device training.

## Notes

Latency is reported per flow but measured per window. The published
`latency_per_window_mean_ms` is 0.342 ms; dividing by `W=10` gives the 0.034 ms
that appears in the paper. Comparing it against the other solutions is only
meaningful because the evaluation stride is 10, so windows do not overlap and
each flow is scored once.

Training stride is a RAM/fidelity trade-off on the board. Stride 1 matches the
paper but produces ~685k windows, roughly 1 GB for the window tensor alone; the
published on-device run used `--train-stride 5`, which is recorded in
`results/edge/s2_vim4_training.json`.

## Files

| Directory | Contents |
|---|---|
| `artifacts/` | `s2_lstm_ae.onnx`, `s2_lstm_ae.onnx.data`, `s2_lstm_ae_weights.pth`, `s2_lstm_ae_weights_seed42.pth`, `s2_lstm_ae_weights_seed43.pth`, `s2_lstm_ae_weights_seed44.pth`, `s2_lstm_ae_weights_seed45.pth`, `s2_lstm_ae_weights_seed46.pth`, `scaler.pkl`, `threshold.json` |
| `edge/` | `s2_vim4_inference.py`, `s2_vim4_training.py` |
| `results/cloud/` | `feature_relevance.json`, `results.json`, `results_seeds.json` |
| `results/edge/` | `s2_vim4_results.json`, `s2_vim4_training.json` |
| `results/cloud/figures/` | `feature_relevance.png`, `roc_curve.png`, `threshold_calibration.png`, `training_curve.png`, `zdr_per_category.png` |
| `results/cloud/diagnostics/` | `composition.json`, `debug_report.json`, `web_feature_ks.json`, `web_score_overlap.png` |
