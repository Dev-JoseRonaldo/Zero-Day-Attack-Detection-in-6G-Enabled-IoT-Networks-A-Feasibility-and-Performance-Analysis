# S5 Isolation Forest

A very different mechanism: instead of reconstructing anything, the forest
isolates points with random axis-aligned splits and scores a flow by how few
splits it takes to separate it. Anomalies isolate quickly.

It is the outlier of the study, and deliberately so. Training takes 0.6 seconds
and it still reaches 94.87% AUC, yet its ZDR collapses to 23.26%: at the 1% FPR
operating point it misses more than three quarters of unseen attacks. It is the
only solution below 100% on the volumetric block. Inference is also the slowest
at 25.6 ms per flow, because traversing 100 trees does not vectorize.

The pairing of the highest efficiency with the worst detection is the evidence
behind one of the paper's claims: computational efficiency alone does not make
a solution viable. Its AUC/ZDR gap also illustrates why the two must be reported
together, since a threshold-free ranking metric can look healthy while the
deployed operating point does not.

## Configuration

| | |
|---|---|
| Estimators | 100 trees |
| Contamination | `auto` |
| Features | all 39 |
| Training samples | 685 232 benign flows |
| Score | negated `score_samples`, so higher = more anomalous |

Hyperparameters are taken from the reference study rather than tuned here, so
that differences between solutions reflect architecture and not search effort.

## Measured results

| Metric | Value | Source |
|---|---|---|
| AUC-ROC | 94.87% ± 0.85 | cloud, 5 seeds |
| ZDR @ 1% FPR | 23.26% ± 11.47 | cloud, 5 seeds |
| F1 | 36.50% | cloud, 5 seeds |
| Effective FPR | 0.98% | cloud, 5 seeds |
| Training (cloud) | 0.6 s | Colab, mean of 5 seeds |
| Training (VIM4) | 1.6 s (2.5x) | board, 5 seed(s) |
| Peak RAM (training) | 969 MB | board |
| Training energy | 0.002 Wh | E = 4.9 W × t |
| Latency | 25.590 ms/flow | board, batch 1 |
| Throughput | 39 flows/s | board |
| Avg CPU | 14% | board |
| Peak RAM (inference) | 1,123 MB | board, whole pipeline |
| Peak temperature | 52.7 °C | board |

Regenerate every published table with `python3 tools/make_tables.py` from the
repository root.

## Running inference

```bash
cd solutions/s5_isolation_forest/edge
python3 s6_vim4_inference.py \
    --model     ../artifacts/isolation_forest.joblib \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/
```

Add `--latency-only` to skip the full evaluation, or `--batch-sweep` to also
measure the throughput curve across batch sizes. See
[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md) for the full option
list and for on-device training.

## Notes

The published `detection_metrics` in `results/cloud/results.json`
(`detection_global`) show AUC 96.51% and ZDR 46.12% for the primary seed, while
Table 1 reports the 5-seed means of 94.87% and 23.26%. The gap is the point: the
Isolation Forest is the only solution whose recall is unstable across seeds,
varying by about +/-11 percentage points, which is itself a finding, since the
reference study reports +/-8. Read `results_seeds.json -> metrics_by_seed` to
see the spread directly.

`results/cloud/val_vs_test_benign.png` shows how well the threshold calibrated
on validation benign traffic transfers to test benign traffic.

## Files

| Directory | Contents |
|---|---|
| `artifacts/` | `isolation_forest.joblib`, `scaler.pkl`, `threshold.json` |
| `edge/` | `s6_vim4_inference.py`, `s6_vim4_training.py` |
| `results/cloud/` | `feature_importance.json`, `results.json`, `results_seeds.json` |
| `results/edge/` | `s6_vim4_results.json`, `s6_vim4_training.json` |
| `results/cloud/figures/` | `feature_importance.png`, `roc_curve.png`, `threshold_calibration.png`, `val_vs_test_benign.png`, `zdr_per_category.png` |
| `results/cloud/diagnostics/` | `composition.json`, `debug_report.json`, `web_feature_ks.json`, `web_score_overlap.png` |

The `s6_` file prefix comes from the original experiment numbering, in which S5 was a class-incremental approach later dropped. Names are kept verbatim so the published code matches what was executed on the board.
