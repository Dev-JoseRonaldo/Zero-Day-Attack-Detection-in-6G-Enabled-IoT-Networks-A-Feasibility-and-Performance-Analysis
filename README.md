# Zero-Day Attack Detection in 6G-Enabled IoT Networks: A Feasibility and Performance Analysis

Artifacts for the paper of the same title. Six one-class anomaly detectors are
trained on benign CICIoT2023 traffic only, evaluated against all 33 attack types
under a Level-1 zero-day protocol, and then deployed on a
[**Khadas VIM4**](docs/HARDWARE.md) acting as an IoT/edge gateway, where
inference cost and from-scratch on-device training cost are measured on the
physical board.

This repository contains the final training notebook, the trained model
artifacts, the scripts that ran on the board, and every measurement file behind
the numbers in the paper. A reviewer can reproduce each reported table without
retraining anything.

```
python3 tools/make_tables.py
```

That command prints all five results tables plus the IVI, reading only the JSON
files in this repository. See [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) for
the mapping from each paper number to the file it comes from.

## Solutions

| Paper | Mechanism | Directory | Detection AUC | ZDR | VIM4 latency |
|---|---|---|---|---|---|
| S1 | Autoencoder | [`solutions/s1_autoencoder`](solutions/s1_autoencoder) | 99.53% | 97.79% | 0.073 ms |
| S2 | LSTM-Autoencoder | [`solutions/s2_lstm_autoencoder`](solutions/s2_lstm_autoencoder) | 99.50% | 97.85% | 0.034 ms |
| S3 | Variational Autoencoder | [`solutions/s3_vae`](solutions/s3_vae) | 99.38% | 97.69% | 0.106 ms |
| S4 | TinyML (PCA + INT8 MLP) | [`solutions/s4_tinyml`](solutions/s4_tinyml) | 99.42% | 97.77% | 1.355 ms |
| S5 | Isolation Forest | [`solutions/s5_isolation_forest`](solutions/s5_isolation_forest) | 94.87% | 23.26% | 25.59 ms |
| S6 | Gaussian Mixture Model | [`solutions/s6_gmm`](solutions/s6_gmm) | 99.40% | 97.79% | 1.703 ms |

S1–S4 use reconstruction error, S5 axis-aligned partitioning, and S6 density.
The three mechanisms are independent, which is what makes their shared failure
on web attacks a property of the feature space rather than of any one model.

> **File-prefix note.** Inside `s5_isolation_forest/` the files are named
> `s6_*`, and inside `s6_gmm/` they are named `s7_*`. The implementation keeps
> the numbering of the original experiment, in which S5 was a
> class-incremental-learning approach that was dropped before submission. The
> names are preserved verbatim so that the published code is byte-identical to
> what was executed. Only the directory names follow the paper.

## Layout

```
solutions/<solution>/
├── train_colab.ipynb        final training notebook (Google Colab, 5 seeds)
├── artifacts/               trained model + preprocessing needed for inference
├── edge/
│   ├── *_vim4_inference.py  inference + latency/resource benchmark on the VIM4
│   └── *_vim4_training.py   from-scratch training on the VIM4
└── results/
    ├── cloud/               Colab measurements, figures and diagnostics
    └── edge/                VIM4 measurements
tools/make_tables.py         regenerates every results table from the JSONs
docs/                        reproduction guide, results map, hardware notes
```

## Quick start

The published measurements need no dependencies beyond the standard library:

```bash
python3 tools/make_tables.py --table 1
python3 tools/make_tables.py --latex        # LaTeX tabular bodies
```

Re-running inference on hardware requires the dataset and the packages in
[`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
cd solutions/s1_autoencoder/edge
python3 s1_vim4_inference.py \
    --model     ../artifacts/s1_ae.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/ \
    --latency-only
```

Full instructions, including the on-device training runs, are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Dataset

[CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) contains
approximately 46.8 M flows from 105 real IoT devices, 33 attack types in 7
categories, 39 statistical features, 97.6% attack / 2.4% benign. It is **not**
redistributed here; download it from the Canadian Institute for Cybersecurity
and point `--data` at the directory of CSV files.

## Protocol

Level 1 is the strictest of the zero-day rigor levels: models never see a single
attack sample during training.

- Training uses benign traffic only; all 33 attack types are unseen classes.
- The benign split is chronological, 78% for training and validation (80/20
  within it) and 22% held out for test, which preserves temporal dynamics and
  any concept drift.
- The anomaly threshold is the 99th percentile of the benign *validation*
  scores, targeting a 1% false positive rate. It is calibrated once and reused
  on the board without recalibration.
- Every solution is trained with 5 seeds (42–46); the paper reports the mean.
- Hyperparameters are taken directly from the original studies, so performance
  differences reflect architecture rather than tuning.


