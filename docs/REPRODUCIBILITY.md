# Reproducing the experiments

Three levels of reproduction, from cheapest to most expensive.

| Level | What it checks | Needs | Time |
|---|---|---|---|
| 1. Regenerate the tables | that every published number traces to a measurement file | Python 3.8+ | seconds |
| 2. Re-run inference | detection and cost metrics, from the released models | dataset + hardware | minutes to hours |
| 3. Retrain from scratch | the whole pipeline end to end | dataset + GPU or board | hours to days |

## Level 1. Regenerate the tables

No dependencies beyond the standard library, and no dataset.

```bash
python3 tools/make_tables.py            # all tables and the IVI
python3 tools/make_tables.py --table 3  # one table
python3 tools/make_tables.py --latex    # LaTeX tabular bodies
```

The script reads only `solutions/*/results/**.json`. Every column is documented
in [`RESULTS_MAP.md`](RESULTS_MAP.md).

## Level 2. Re-run inference from the released models

### Dataset

Download [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) and
unpack the CSV part of the distribution. `--data` expects the directory holding
the per-attack CSV files; the scripts index them by file name and stream them
one attack class at a time, so the full dataset never has to fit in RAM.

### Environment

```bash
pip install -r requirements.txt
```

`onnxruntime` is needed only for S1–S4 (the ONNX models); S5 and S6 run in pure
scikit-learn. `psutil` drives the resource sampler and `torch` is needed only
for the on-device training scripts, not for inference.

Version pinning matters more than usual for S5 and S6: `joblib` refuses to load
an estimator pickled by an incompatible scikit-learn. The released `.joblib`
files were produced with the versions in `requirements.txt`.

### Running

```bash
cd solutions/s1_autoencoder/edge

# latency and resource benchmark only, no full evaluation
python3 s1_vim4_inference.py \
    --model     ../artifacts/s1_ae.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/ \
    --latency-only

# full evaluation, reproducing the published *_vim4_results.json
python3 s1_vim4_inference.py \
    --model     ../artifacts/s1_ae.onnx \
    --scaler    ../artifacts/scaler.pkl \
    --threshold ../artifacts/threshold.json \
    --data      /path/to/CICIoT2023/ \
    --batch-sweep \
    --output    ./s1_vim4_results_replication.json
```

S4 additionally needs `--mask ../artifacts/pearson_mask.npy` and
`--pca ../artifacts/pca.pkl`, since its preprocessing is part of the measured
pipeline. S5 and S6 take `--model ../artifacts/*.joblib` instead of an ONNX
file. Each solution's README gives its exact invocation.

Useful options, common to all six scripts:

| Option | Default | Effect |
|---|---|---|
| `--max-samples` | 200000 | cap per attack type; this cap produces the edge run's lower aggregate ZDR (see RESULTS_MAP) |
| `--n-warmup` | 100 | inferences discarded before timing, to exclude allocation and cache effects |
| `--n-measure` | 1000 | individually timed inferences |
| `--latency-only` | off | skip the full evaluation |
| `--batch-sweep` | off | also sweep batch sizes for the throughput curve |
| `--use-nnapi` | off | route through the VIM4 NPU; requires a quantized INT8 ONNX, which this work does not ship |

### On other hardware

The scripts have no VIM4-specific dependency except the temperature read, which
falls back gracefully when `/sys/class/thermal` is unavailable. Detection
metrics are FP32 and hardware-independent, so they should reproduce exactly on
any machine. Latency, CPU, RAM and temperature obviously will not.

## Level 3. Retrain from scratch

### In the cloud

Open `solutions/<solution>/train_colab.ipynb` in Google Colab, point the
dataset cell at your copy of CICIoT2023, and run all cells. The notebooks
retrain all five seeds (42–46), rewrite `results.json`, `results_seeds.json`,
`threshold.json` and the figures, and re-export the ONNX or joblib model.

The neural notebooks (S1–S4) expect a GPU runtime; the T4 offered by the free
tier is what the paper used. S5 and S6 are CPU-only.

Exact runtimes are not reproducible even on identical hardware, because Colab
allocates different GPUs across sessions, and the paper's own S3 numbers come
from a re-run whose per-seed times differ by roughly a factor of two from an
earlier run of the same notebook. Detection metrics, however, are stable: the
inter-seed standard deviation is below 0.06 percentage points for the five
strong detectors.

### On the board

```bash
cd solutions/s1_autoencoder/edge
python3 s1_vim4_training.py \
    --data   /path/to/CICIoT2023/ \
    --output ./s1_vim4_training_replication.json
```

`--n-seeds` defaults to 1 for the neural solutions. Budget accordingly: on the
VIM4 the LSTM-AE takes about 3.2 hours per seed and the VAE about 2 hours,
while the Isolation Forest finishes in under two seconds. S2 also accepts
`--train-stride`, which trades RAM for fidelity. Stride 1 matches the paper
but needs roughly 1 GB just for the window tensor.

## Known deviations

- **S3 notebook ships without cell outputs.** Five of the six notebooks are the
  executed copies, so their printed metrics can be read against the JSON files
  directly. `s3_vae/train_colab.ipynb` is the same code but cleared: the
  published S3 results come from a re-run on a newer Colab runtime (torch
  2.12.0+cu130, recorded in `results.json`) whose executed copy was not
  retained, and shipping the older execution instead would have embedded
  training times that contradict `results_seeds.json`. Architecture,
  hyperparameters and data pipeline are unchanged between the two runs, with
  the earlier one reaching AUC 99.387% against 99.382%, and the JSON files
  under `results/` are authoritative.
- **Seed counts differ between the two training environments.** The cloud run
  uses 5 seeds for every solution. The board run uses 5 seeds for S5 and S6 but
  1 seed for S1–S4, for the runtime reasons above. `n_seeds` in each
  `*_vim4_training.json` records which.
- **File prefixes.** In `s5_isolation_forest/` the files are `s6_*` and in
  `s6_gmm/` they are `s7_*`, preserving the original experiment numbering. See
  the note in the root README.
