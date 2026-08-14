# Hardware and measurement methodology

## The edge node

A **Khadas VIM4** single-board computer standing in for an IoT/edge gateway.
Every latency, CPU, RAM, temperature and on-device training figure in this
repository was measured on the physical board pictured below, not on an
emulator or a simulated profile.

![The Khadas VIM4 used for the experiments, with its heatsink and active cooling fan, connected over Ethernet during a measurement run.](images/khadas_vim4.png)

| | |
|---|---|
| SoC | Amlogic A311D2, octa-core big.LITTLE |
| CPU | 4x ARM Cortex-A73 @ 2.2 GHz + 4x Cortex-A53 @ 2.0 GHz |
| NPU | 3.2 TOPS, INT8 |
| RAM | 8 GB LPDDR4X |
| OS | Linux 5.15, aarch64 |
| Runtime | ONNX Runtime with `CPUExecutionProvider`, FP32, `intra_op_num_threads=4` |

Inference runs on the four Cortex-A73 big cores. **The NPU is not used.** It
requires INT8 quantized models routed through NNAPI; the scripts expose
`--use-nnapi` for that path, but the paper's measurements are all FP32 on CPU,
and NPU-accelerated inference is listed as future work. The one INT8 artifact
in the repository, `s4_tinyml/artifacts/s4_ae_int8_weights.pth`, is a PyTorch
quantized state_dict used to report S4's model footprint, not an ONNX model
deployed on the NPU.

## The cloud node

Google Colab. The neural solutions (S1–S4) trained on an NVIDIA Tesla T4; the
classical ones (S5, S6) are CPU-only by construction, since scikit-learn's
`IsolationForest` and `GaussianMixture` have no GPU backend, and neither needed
one, the GMM reaching autoencoder-level detection in 116 s of CPU time.

Colab is a shared environment with no allocation guarantees, so wall-clock
training times are indicative rather than exactly reproducible. This is why the
paper reports the on-device times separately, measured on dedicated hardware.

## How each quantity was measured

**Latency.** 50–100 warmup inferences are discarded first, so that one-off
memory allocation and runtime cache population do not contaminate the numbers,
followed by 500–1000 individually timed single-sample runs using
`time.perf_counter()`. The mean and the P50/P95/P99 percentiles are all
reported. Percentiles matter here more than the mean: a gateway that meets its
deadline on average but misses it 1% of the time drops flows, and the spread
between mean and P99 is where the Isolation Forest's sequential tree traversal
shows up (25.6 ms mean against 37.7 ms at P99).

The natural unit differs by solution. S2 consumes 10-flow windows, so its
per-flow latency is the per-window measurement divided by 10. S4's total
includes a Python preprocessing stage (StandardScaler, Pearson filter, PCA
projection) that is 94% of its latency; its reported percentiles cover the
ONNX model alone.

**CPU, RAM and temperature.** A background thread samples them while the main
thread runs, so that monitoring never appears inside a timed region. RAM is
resident set size, read from `psutil` with a `/proc/self/status` fallback.
Temperature comes from `/sys/class/thermal`.

Reported peak RAM is the RSS of the whole evaluation process, not the model
footprint. This is why it sits in a narrow 927–1205 MB band across solutions
whose models span 16 KB to 245 KB: the figure is dominated by the streaming
CSV pipeline. It answers "will this deployment fit in 8 GB", not "how big is
this model", which is the model-size column of Table 1.

**Energy.** Estimated as `E = P * t` with an average board power of `P = 4.9 W`
(0.96 A at 5.1 V), measured on this board rather than taken from a datasheet.
A single average power figure ignores the difference between an idle core and a
saturated one, so these are estimates, not instrumented measurements. The paper
reports a 2.5 W lower-bound sensitivity check alongside them, and in the IVI
the constant cancels out entirely (see RESULTS_MAP).

**Thermal behaviour.** The peak across all runs was 60.3 °C, about 15 °C above
idle and well under the A311D2's 95 °C throttling threshold, so no run was
thermally limited, and the latency figures are not depressed by throttling.

## Deployment pipeline

Identical for all six solutions:

1. Model artifacts and the dataset are transferred to the board.
2. S1–S4 are exported to ONNX and executed through ONNX Runtime; S5 and S6 are
   serialized with joblib and executed in scikit-learn.
3. The dataset is processed in streaming fashion, one attack class at a time,
   with a 200 000-flow cap per type, to respect the 8 GB of RAM.
4. Thresholds calibrated in the cloud are reused without recalibration,
   mirroring a real deploy-and-forget scenario.

One implementation detail is worth noting because it is a genuine ARM-specific
finding rather than a portability workaround: the GMM must run in float64 on
this board. Its Cholesky fit is sensitive to numerical precision, and ARM's
OpenBLAS is more likely than the x86 MKL used during training to fail with a
"not positive definite" error on ill-conditioned covariances in float32.
