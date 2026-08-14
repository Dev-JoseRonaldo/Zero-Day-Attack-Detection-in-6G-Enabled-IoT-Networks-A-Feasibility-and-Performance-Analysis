# Results map

Every number reported in the paper, and the file it comes from. Run
`python3 tools/make_tables.py` from the repository root to regenerate all of
them; the script reads nothing but the files listed here.

## The two evaluation runs

The repository contains measurements from two distinct runs, and they are not
interchangeable. Confusing them is the easiest mistake to make when reading the
JSON files, so the distinction is stated up front.

| | Cloud run | Edge run |
|---|---|---|
| Where | Google Colab (Tesla T4 for S1–S4, CPU for S5–S6) | Khadas VIM4, ARM Cortex-A73 |
| File | `results/cloud/results_seeds.json` | `results/edge/*_vim4_results.json` |
| Test set | **full** attack corpus (~45.7 M flows) | capped at **200 000 flows per attack type** (~4.3 M total), to fit the board's 8 GB of RAM |
| Seeds | 5 (42–46) | 1 (seed 42 model) |
| Used in the paper for | all detection metrics (Tables 1 and 2, heatmap) | all cost metrics (Table 3): latency, throughput, CPU, RAM, temperature |

Both runs use FP32, so detection quality is hardware-independent and the paper
takes it from the cloud run. The edge JSON also carries a `detection_metrics`
block, but its aggregate ZDR is lower (82.6% for S1 rather than 97.79%)
**purely because of the per-type cap**: capping equalizes the weight of rare
web and reconnaissance types that every solution detects poorly, whereas the
full corpus is 90% volumetric traffic that every solution detects perfectly.
That block is published for completeness and is not quoted in the paper.

The same effect is quantified deliberately in
`s1_autoencoder/results/cloud/results_normalized.json`, whose `global` object
holds the equal-weighting sensitivity check cited in the per-category section
(`auc_mse` 0.9554 and `zdr_mse` 0.7958, reported as "AUC drops from 99.5% to
95.5% and ZDR from 97.8% to 79.6%").

## Overall detection performance (Table 1)

Source: `solutions/<sol>/results/cloud/results_seeds.json`

| Column | Key |
|---|---|
| AUC | `mean_std["AUC-ROC"].mean` |
| ZDR | `mean_std["ZDR"].mean` |
| F1 | `mean_std["F1-Score"].mean` |
| FPR | `mean_std["FPR"].mean` |
| Training | mean of `train_times_s` over the 5 seeds |

The **Model** column mixes two provenances, so `tools/make_tables.py` names the
exact file for each entry rather than applying a single rule:

| Solution | File | Size |
|---|---|---|
| S1 AE | `artifacts/s1_ae.onnx.data` (ONNX weight payload) | 36 KB |
| S2 LSTM-AE | `artifacts/s2_lstm_ae.onnx.data` (ONNX weight payload) | 245 KB |
| S3 VAE | `artifacts/s3_vae_weights.pth` (PyTorch state_dict) | 57 KB |
| S4 TinyML | `artifacts/s4_ae_fp32.onnx` (graph with inline weights) | 16 KB |
| S5 IF | `artifacts/isolation_forest.joblib` | 232 KB |
| S6 GMM | `artifacts/gaussian_mixture.joblib` | 96 KB |

## ZDR per attack type (Table 2)

Source: `results/cloud/results_seeds.json` → `per_category_primary` (seed 42,
full test set).

The first row collapses the 19 volumetric types (12 `DDoS-*`, 4 `DoS-*`,
3 `Mirai-*`) into an unweighted mean. Only the Isolation Forest falls below
100% there, at 57.6%, with a per-type range of 0.1%–99.9%. The remaining rows
are read straight from the corresponding keys. `Uploading_Attack` exists in the
JSON but is not among the discriminant types listed in the paper's table.

## Inference cost on the VIM4 (Table 3)

Source: `results/edge/*_vim4_results.json`

| Column | Key |
|---|---|
| Latency/sample | `latency_batch1.latency_mean_ms` |
| P95 / P99 | `latency_batch1.latency_p95_ms` / `latency_p99_ms` |
| Throughput | `latency_batch1.throughput_fps` |
| Avg CPU | `resources_inference.cpu_mean_pct` |
| Peak RAM | `resources_inference.ram_peak_mb` |
| Temperature | `resources_inference.temp_peak_c` |

Two solutions deviate from that shape and use a `latency` object instead:

- **S2** measures whole 10-flow windows. `latency_per_window_mean_ms` is
  0.342 ms; the per-flow figure of 0.034 ms in the paper is that value divided
  by the window size.
- **S4** splits the pipeline: `latency_preproc_mean_ms` 1.280 ms +
  `latency_model_mean_ms` 0.075 ms = `latency_total_mean_ms` 1.355 ms. The
  percentiles reported are those of the ONNX model alone, which is why they are
  smaller than the mean total. Preprocessing is ~94% of S4's latency and about
  17 times slower than the network it feeds.

Peak RAM sits in a narrow 927–1205 MB band across very different models because
it is dominated by the streaming CSV evaluation pipeline, not by the models
themselves, all of which are under 250 KB.

Each `*_vim4_results.json` also carries a `batch_sweep` object behind the claim
that the autoencoders exceed one million flows/s at batch 1000.

## On-device training versus cloud (Table 4)

Sources: `results/edge/*_vim4_training.json` and the cloud `train_times_s`.

| Column | Key |
|---|---|
| Seeds | `n_seeds` |
| VIM4 | `train_time_mean_s` |
| Cloud | mean of `train_times_s` in `results_seeds.json` |
| Peak RAM | `ram_peak_max_mb` |

The neural solutions were retrained on the board with a single seed because a
full 5-seed sweep would have taken over a day for the LSTM-AE alone; the
classical models ran all 5. The ratio column in the paper is computed from the
rounded times for S5 (1.6 s / 0.6 s = 2.6x); the script uses full precision and
prints 2.5x.

## Energy (Table 5)

Estimated as `E = P * t` with `P = 4.9 W`, measured on this board. Training time
comes from `*_vim4_training.json`, evaluation wall time from `eval_time_s` in
`*_vim4_results.json`.

## IoT Viability Index (IVI)

```
IVI = (0.20*AUC + 0.30*ZDR + 0.15*(1-FPR)) / (0.15*Lat_n + 0.10*RAM_n + 0.10*En_n)
```

- `AUC`, `ZDR`, `FPR` come from the cloud run, as in Table 1.
- `Lat_n` is the VIM4 per-sample latency, divided by the maximum across the six.
- `RAM_n` is the VIM4 peak inference RAM, divided by the maximum.
- `En_n` is the VIM4 **training** energy, divided by the maximum.

The energy term is training rather than inference energy. Under a fixed-power
model, inference energy is proportional to latency and would merely duplicate
`Lat_n`; using training energy instead makes the index capture both the
recurring cost of inference and the one-off cost of local retraining. The
assumed power cancels in the normalization, since
`(P*t) / (P*t_max) = t / t_max`, so `En_n` is invariant to the 4.9 W figure and
inherits the robustness of the measured time.

Because every cost term is normalized against the set being compared, the index
is **comparative and unbounded**. A value of 7.0 is not a score out of ten; it
means only that the standard autoencoder sits at the top of this particular
group of six on this particular board. Removing a solution changes everyone
else's value.

`tools/make_tables.py --table ivi` prints the normalized terms alongside the
result, so the decomposition can be checked term by term.

## Figures

`results/cloud/figures/` holds the per-solution plots produced by the training
notebooks: `roc_curve.png`, `training_curve.png`, `threshold_calibration.png`,
`zdr_per_category.png`, and the feature-relevance plots. S4 additionally has
`pca_variance.png` and `pearson_correlation.png` documenting its dimensionality
reduction; S5 and S6 have `val_vs_test_benign.png` showing threshold transfer
between the validation and test benign distributions.

`results/cloud/diagnostics/` supports the paper's central per-category claim.
`composition.json` records the exact class composition of the evaluation set,
`web_feature_ks.json` holds the Kolmogorov-Smirnov distances between benign and
web-attack traffic per feature, and `web_score_overlap.png` shows the score
distributions overlapping. Together they are the evidence that web attacks are
not separable in the 39-feature CICIoT2023 flow space, which is why three
independent detection mechanisms converge on the same ~0.80 AUC ceiling there.
