# S3 Variational Autoencoder

An autoencoder whose encoder emits a distribution rather than a point. Inputs
map to a 16-dimensional Gaussian latent space and the loss adds a KL term,
`L = L_rec + beta * D_KL`, that regularizes the latent geometry.

The regularization does not help here. Detection lands slightly below the plain
autoencoder on every category, and it is the weakest of the six on web attacks
(1.3-3.8%), while training on the board costs 2 hours, a 28.1x penalty over the
cloud and the worst ratio in the study.

## Configuration

| | |
|---|---|
| Encoder | `[39 -> 64 -> 32]`, BatchNorm + ReLU + Dropout 0.3 |
| Latent | `mu` / `logvar`, 16 dimensions, reparameterization trick |
| Decoder | `[16 -> 32 -> 64 -> 39]` |
| Parameters | 11 271 |
| Loss | `MSE + beta_kl * KL`, `beta_kl = 0.1` |
| Augmentation | mixup, alpha 0.2, applied to 50% of batches |
| Score | reconstruction MSE |

Hyperparameters are taken from the reference study rather than tuned here, so
that differences between solutions reflect architecture and not search effort.

## Measured results

| Metric | Value | Source |
|---|---|---|
| AUC-ROC | 99.38% ± 0.01 | cloud, 5 seeds |
| ZDR @ 1% FPR | 97.69% ± 0.00 | cloud, 5 seeds |
| F1 | 98.83% | cloud, 5 seeds |
| Effective FPR | 1.12% | cloud, 5 seeds |
| Training (cloud) | 254 s | Colab, mean of 5 seeds |
| Training (VIM4) | 7,120 s (28.1x) | board, 1 seed(s) |
| Peak RAM (training) | 908 MB | board |
| Training energy | 9.691 Wh | E = 4.9 W × t |
| Latency | 0.106 ms/flow | board, batch 1 |
| Throughput | 9,432 flows/s | board |
| Avg CPU | 61% | board |
| Peak RAM (inference) | 954 MB | board, whole pipeline |
| Peak temperature | 57.1 °C | board |

Regenerate every published table with `python3 tools/make_tables.py` from the
repository root.

## Running inference

```bash
cd solutions/s3_vae/edge
python3 s3_vim4_inference.py \
    --model     ../artifacts/s3_vae.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/
```

Add `--latency-only` to skip the full evaluation, or `--batch-sweep` to also
measure the throughput curve across batch sizes. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md) for the full option
list and for on-device training.

## Notes

`train_colab.ipynb` ships without cell outputs, unlike the other five. It is the
code that produced these results, but the reported S3 run was executed on a
newer Colab runtime (torch 2.12.0+cu130, recorded in `results.json`) and that
executed copy was not retained. The alternative, shipping an earlier execution
of the same notebook, would have embedded training times contradicting
`results_seeds.json`, so the notebook was cleared instead. The two runs differ
only in runtime, reaching AUC 99.387% then against 99.382% now, with identical
architecture, hyperparameters and data pipeline. The JSON files under `results/`
are authoritative.

`results/cloud/results.json` reports two thresholds. The paper uses
`threshold_percentile` (99th percentile, 1% target FPR); `threshold_kde` is a
kernel-density alternative kept for comparison, which raises ZDR to 97.99% but
lets FPR rise to 3.97%.

## Files

| Directory | Contents |
|---|---|
| `artifacts/` | `best_model.pth`, `s3_vae.onnx`, `s3_vae.onnx.data`, `s3_vae_weights.pth`, `s3_vae_weights_seed42.pth`, `s3_vae_weights_seed43.pth`, `s3_vae_weights_seed44.pth`, `s3_vae_weights_seed45.pth`, `s3_vae_weights_seed46.pth`, `scaler.pkl`, `threshold.json` |
| `edge/` | `s3_vim4_inference.py`, `s3_vim4_training.py` |
| `results/cloud/` | `feature_relevance.json`, `results.json`, `results_seeds.json` |
| `results/edge/` | `s3_vim4_results.json`, `s3_vim4_training.json` |
| `results/cloud/figures/` | `feature_relevance.png`, `roc_curve.png`, `threshold_calibration.png`, `training_curve.png`, `zdr_per_category.png` |
| `results/cloud/diagnostics/` | `composition.json`, `debug_report.json`, `web_feature_ks.json`, `web_score_overlap.png` |
