# S1 Standard Autoencoder

A fully connected autoencoder trained to reconstruct benign traffic. The
anomaly score is the per-sample reconstruction error
`s(x) = (1/n) * sum_i (x_i - r_i)^2`: a flow the network cannot rebuild from
its 32-dimensional bottleneck is one it has never seen a pattern like.

It is the baseline of the study and, once on-device training cost is folded in,
the best overall trade-off of the six, with the top IVI (7.0), sub-0.1 ms
inference, and 18 minutes to retrain from scratch on the board.

## Configuration

| | |
|---|---|
| Architecture | `[39 -> 64 -> 32 -> 64 -> 39]`, ReLU, Dropout 0.1 |
| Parameters | 9 287 |
| Score | reconstruction MSE |
| Optimizer | Adam, lr 1e-3, weight decay 1e-5, grad clip 1.0 |
| Training | batch 256, max 50 epochs, early stopping patience 10 |

Hyperparameters are taken from the reference study rather than tuned here, so
that differences between solutions reflect architecture and not search effort.

## Measured results

| Metric | Value | Source |
|---|---|---|
| AUC-ROC | 99.53% ± 0.01 | cloud, 5 seeds |
| ZDR @ 1% FPR | 97.79% ± 0.01 | cloud, 5 seeds |
| F1 | 98.88% | cloud, 5 seeds |
| Effective FPR | 1.17% | cloud, 5 seeds |
| Training (cloud) | 550 s | Colab, mean of 5 seeds |
| Training (VIM4) | 1,079 s (2.0x) | board, 1 seed(s) |
| Peak RAM (training) | 728 MB | board |
| Training energy | 1.468 Wh | E = 4.9 W × t |
| Latency | 0.073 ms/flow | board, batch 1 |
| Throughput | 13,671 flows/s | board |
| Avg CPU | 23% | board |
| Peak RAM (inference) | 992 MB | board, whole pipeline |
| Peak temperature | 57.7 °C | board |

Regenerate every published table with `python3 tools/make_tables.py` from the
repository root.

## Running inference

```bash
cd solutions/s1_autoencoder/edge
python3 s1_vim4_inference.py \
    --model     ../artifacts/s1_ae.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/
```

Add `--latency-only` to skip the full evaluation, or `--batch-sweep` to also
measure the throughput curve across batch sizes. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md) for the full option
list and for on-device training.

## Notes

`results/cloud/results_normalized.json` is unique to this solution. It holds the
equal-weighting sensitivity check quoted in the paper: with a per-category
sample cap, AUC falls from 99.5% to 95.5% and ZDR from 97.8% to 79.6%,
confirming that the ~99% aggregate is carried by volumetric traffic. Its
`sigma2_f` object also records per-feature residual variances, and
`results/cloud/feature_relevance_by_group.json` breaks feature relevance down by
attack group.

## Files

| Directory | Contents |
|---|---|
| `artifacts/` | `best_model.pth`, `s1_ae.onnx`, `s1_ae.onnx.data`, `s1_ae_weights.pth`, `s1_ae_weights_seed42.pth`, `s1_ae_weights_seed43.pth`, `s1_ae_weights_seed44.pth`, `s1_ae_weights_seed45.pth`, `s1_ae_weights_seed46.pth`, `scaler.pkl`, `threshold.json` |
| `edge/` | `s1_vim4_inference.py`, `s1_vim4_training.py` |
| `results/cloud/` | `feature_relevance.json`, `feature_relevance_by_group.json`, `results.json`, `results_normalized.json`, `results_seeds.json` |
| `results/edge/` | `s1_vim4_results.json`, `s1_vim4_training.json` |
| `results/cloud/figures/` | `feature_relevance.png`, `feature_relevance_by_group.png`, `normalized_score_comparison.png`, `roc_curve.png`, `threshold_calibration.png`, `training_curve.png`, `zdr_per_category.png` |
| `results/cloud/diagnostics/` | `composition.json`, `debug_report.json`, `web_feature_ks.json`, `web_score_overlap.png` |
