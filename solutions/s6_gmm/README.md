# S6 Gaussian Mixture Model

A density model: five full-covariance Gaussians fitted to benign traffic, with
the negative log-likelihood as the anomaly score. Low likelihood under the
benign mixture means anomalous.

It is the quiet success of the study. With no neural network and no GPU it
matches the autoencoders (99.40% AUC, 97.79% ZDR) after 116 s of CPU training,
and it retrains on the board in 171 s, a 1.5x penalty and the mildest of the six.
It ranks third on the IVI (5.8), held back only by 1.7 ms inference and the
highest peak RAM.

It is also the third independent mechanism, alongside reconstruction and
partitioning, and it fails on web attacks exactly where the others do. Three
unrelated families hitting the same ceiling is what points at the feature space
rather than the models.

## Configuration

| | |
|---|---|
| Components | `K = 5` |
| Covariance | `full`, `reg_covar = 1e-6` |
| Iterations | `n_init = 1`, `max_iter = 200` |
| Features | all 39 |
| Training samples | 685 232 benign flows |
| Score | negated log-likelihood, so higher = more anomalous |

Hyperparameters are taken from the reference study rather than tuned here, so
that differences between solutions reflect architecture and not search effort.

## Measured results

| Metric | Value | Source |
|---|---|---|
| AUC-ROC | 99.40% ± 0.05 | cloud, 5 seeds |
| ZDR @ 1% FPR | 97.79% ± 0.04 | cloud, 5 seeds |
| F1 | 98.88% | cloud, 5 seeds |
| Effective FPR | 1.11% | cloud, 5 seeds |
| Training (cloud) | 116 s | Colab, mean of 5 seeds |
| Training (VIM4) | 171 s (1.5x) | board, 5 seed(s) |
| Peak RAM (training) | 1,568 MB | board |
| Training energy | 0.233 Wh | E = 4.9 W × t |
| Latency | 1.703 ms/flow | board, batch 1 |
| Throughput | 587 flows/s | board |
| Avg CPU | 45% | board |
| Peak RAM (inference) | 1,205 MB | board, whole pipeline |
| Peak temperature | 58.0 °C | board |

Regenerate every published table with `python3 tools/make_tables.py` from the
repository root.

## Running inference

```bash
cd solutions/s6_gmm/edge
python3 s7_vim4_inference.py \
    --model     ../artifacts/gaussian_mixture.joblib \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/
```

Add `--latency-only` to skip the full evaluation, or `--batch-sweep` to also
measure the throughput curve across batch sizes. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md) for the full option
list and for on-device training.

## Notes

The GMM must run in float64 on the board. Its Cholesky fit is sensitive to
numerical precision, and ARM's OpenBLAS is more prone than the x86 MKL used
during training to fail with a "not positive definite" error on ill-conditioned
covariances in float32. The inference script casts accordingly, and the comment
in `edge/s7_vim4_inference.py` documents it at the call site.

`results/cloud/val_vs_test_benign.png` shows how well the threshold calibrated
on validation benign traffic transfers to test benign traffic.

## Files

| Directory | Contents |
|---|---|
| `artifacts/` | `gaussian_mixture.joblib`, `scaler.pkl`, `threshold.json` |
| `edge/` | `s7_vim4_inference.py`, `s7_vim4_training.py` |
| `results/cloud/` | `feature_importance.json`, `results.json`, `results_seeds.json` |
| `results/edge/` | `s7_vim4_results.json`, `s7_vim4_training.json` |
| `results/cloud/figures/` | `feature_importance.png`, `roc_curve.png`, `threshold_calibration.png`, `val_vs_test_benign.png`, `zdr_per_category.png` |
| `results/cloud/diagnostics/` | `composition.json`, `debug_report.json`, `web_feature_ks.json`, `web_score_overlap.png` |

The `s7_` file prefix comes from the original experiment numbering, in which S5 was a class-incremental approach later dropped. Names are kept verbatim so the published code matches what was executed on the board.
