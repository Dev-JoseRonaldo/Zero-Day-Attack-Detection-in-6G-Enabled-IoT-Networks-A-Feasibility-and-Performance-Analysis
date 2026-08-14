# S4 TinyML MLP Autoencoder

A footprint-first design: reduce the input, then run a very small network. The
39 features pass through a Pearson filter that drops mutually correlated
columns (29 remain), then PCA down to 20 components holding 96.6% of the
variance, and finally an MLP autoencoder of 2 684 parameters whose weights are
quantized to 8-bit integers.

It matches the full-size autoencoders on detection with a 16 KB model, and
ranks second on the IVI (6.6). Its instructive result is the latency
decomposition: preprocessing costs 1.280 ms against 0.075 ms for the network
itself, so 94% of its inference time is spent in the dimensionality reduction,
about 17 times more than in the model it feeds. Shrinking the network is not
the same as shrinking the pipeline.

## Configuration

| | |
|---|---|
| Pipeline | `39 -> StandardScaler -> Pearson(rho > 0.95) -> 29 -> PCA -> 20` |
| PCA variance | 96.62% retained |
| Network | `[20 -> 32 -> 16 -> 8 -> 16 -> 32 -> 20]`, Dropout 0.1 |
| Parameters | 2 684, weights quantized to INT8 |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-5, grad clip 1.0 |
| Training | batch 512, max 80 epochs, early stopping patience 10 |
| Score | reconstruction MSE in PCA space |

Hyperparameters are taken from the reference study rather than tuned here, so
that differences between solutions reflect architecture and not search effort.

## Measured results

| Metric | Value | Source |
|---|---|---|
| AUC-ROC | 99.42% ± 0.01 | cloud, 5 seeds |
| ZDR @ 1% FPR | 97.77% ± 0.02 | cloud, 5 seeds |
| F1 | 98.87% | cloud, 5 seeds |
| Effective FPR | 1.14% | cloud, 5 seeds |
| Training (cloud) | 458 s | Colab, mean of 5 seeds |
| Training (VIM4) | 1,202 s (2.6x) | board, 1 seed(s) |
| Peak RAM (training) | 1,195 MB | board |
| Training energy | 1.636 Wh | E = 4.9 W × t |
| Latency | 1.355 ms/flow | board, batch 1 |
| Throughput | 738 flows/s | board |
| Avg CPU | 53% | board |
| Peak RAM (inference) | 943 MB | board, whole pipeline |
| Peak temperature | 60.3 °C | board |

Regenerate every published table with `python3 tools/make_tables.py` from the
repository root.

## Running inference

```bash
cd solutions/s4_tinyml/edge
python3 s4_vim4_inference.py \
    --model     ../artifacts/s4_ae_fp32.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --mask      ../artifacts/pearson_mask.npy \
    --pca       ../artifacts/pca.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/
```

Add `--latency-only` to skip the full evaluation, or `--batch-sweep` to also
measure the throughput curve across batch sizes. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md) for the full option
list and for on-device training.

## Notes

`artifacts/` carries the full preprocessing state, not just the network:
`scaler.pkl`, `pearson_mask.npy` (the boolean mask of kept columns),
`pearson_kept_features.json` (their names) and `pca.pkl`. All four are required
at inference, because the mask and the PCA basis were fitted on benign training
data only and refitting them would leak test information.

`s4_ae_int8_weights.pth` is the INT8 quantized state_dict used for the model
footprint. Inference in the paper runs the FP32 ONNX on CPU; the NPU path is
future work.

## Files

| Directory | Contents |
|---|---|
| `artifacts/` | `pca.pkl`, `pearson_kept_features.json`, `pearson_mask.npy`, `s4_ae_fp32.onnx`, `s4_ae_fp32.onnx.data`, `s4_ae_int8_weights.pth`, `s4_ae_weights.pth`, `s4_tinyml_weights_seed42.pth`, `s4_tinyml_weights_seed43.pth`, `s4_tinyml_weights_seed44.pth`, `s4_tinyml_weights_seed45.pth`, `s4_tinyml_weights_seed46.pth`, `scaler.pkl`, `threshold.json` |
| `edge/` | `s4_vim4_inference.py`, `s4_vim4_training.py` |
| `results/cloud/` | `feature_relevance.json`, `results.json`, `results_seeds.json` |
| `results/edge/` | `s4_vim4_results.json`, `s4_vim4_training.json` |
| `results/cloud/figures/` | `feature_relevance.png`, `pca_variance.png`, `pearson_correlation.png`, `roc_curve.png`, `threshold_calibration.png`, `training_curve.png`, `zdr_per_category.png` |
| `results/cloud/diagnostics/` | `composition.json`, `debug_report.json`, `web_feature_ks.json`, `web_score_overlap.png` |
