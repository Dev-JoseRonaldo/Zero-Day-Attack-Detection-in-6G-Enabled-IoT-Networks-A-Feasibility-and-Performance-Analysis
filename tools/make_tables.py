#!/usr/bin/env python3
"""Regenerate every results table of the paper from the published JSON files.

    python3 tools/make_tables.py              # all tables
    python3 tools/make_tables.py --table 1    # a single table
    python3 tools/make_tables.py --latex      # LaTeX bodies instead of text

Nothing is recomputed from raw traffic here: the script only reads the JSON
files under solutions/*/results/ and formats them exactly as they appear in
the paper. Its purpose is to let a reviewer confirm that every number printed
in the paper is traceable to a published measurement file.

Sources
-------
solutions/<sol>/results/cloud/results_seeds.json
        Google Colab training/evaluation, 5 seeds (42-46), full test set.
        -> detection metrics (Table 1), per-attack-type ZDR (Table 2),
           cloud training time (Table 1, Table 4).

solutions/<sol>/results/edge/<prefix>_vim4_results.json
        Khadas VIM4 inference run. -> latency, throughput, CPU, RAM,
        temperature (Table 3) and evaluation wall time (Table 5).

solutions/<sol>/results/edge/<prefix>_vim4_training.json
        Khadas VIM4 from-scratch training run. -> on-device training time and
        peak RAM (Table 4), training energy (Table 5, IVI).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOLUTIONS_DIR = os.path.join(ROOT, "solutions")

# Paper label -> (directory, file prefix used inside that directory).
# The prefix differs from the paper label for the last two solutions: the
# implementation files keep the numbering of the original experiment, in which
# S5 was a class-incremental approach that was later dropped. File names are
# preserved verbatim so the published code matches what was executed.
SOLUTIONS = [
    ("S1 AE", "s1_autoencoder", "s1"),
    ("S2 LSTM-AE", "s2_lstm_autoencoder", "s2"),
    ("S3 VAE", "s3_vae", "s3"),
    ("S4 TinyML", "s4_tinyml", "s4"),
    ("S5 IF", "s5_isolation_forest", "s6"),
    ("S6 GMM", "s6_gmm", "s7"),
]

# Average board power used for the energy estimate E = P * t, in watts.
# Measured on the same Khadas VIM4 board (0.96 A x 5.1 V) and reported in the
# paper. Note that this constant cancels out in the IVI, because the energy
# term enters normalized: (P*t) / (P*t_max) = t / t_max.
POWER_W = 4.9

# Size of the artifact each solution actually ships, in bytes -> KiB.
# The paper's "Model" column mixes two provenances, so the exact file behind
# every number is named here rather than inferred by a rule.
MODEL_SIZE_FILE = {
    "S1 AE": "s1_ae.onnx.data",           # ONNX weight payload
    "S2 LSTM-AE": "s2_lstm_ae.onnx.data",  # ONNX weight payload
    "S3 VAE": "s3_vae_weights.pth",        # PyTorch state_dict
    "S4 TinyML": "s4_ae_fp32.onnx",        # ONNX graph (weights are inline)
    "S5 IF": "isolation_forest.joblib",    # joblib dump
    "S6 GMM": "gaussian_mixture.joblib",   # joblib dump
}

# The 19 volumetric attack types collapsed into a single row in Table 2.
VOLUMETRIC_PREFIXES = ("DDoS-", "DoS-", "Mirai-")

# Rows of Table 2, in paper order, after the collapsed volumetric row.
PERCAT_ROWS = [
    "Recon-HostDiscovery",
    "Recon-PortScan",
    "Recon-OSScan",
    "Recon-PingSweep",
    "VulnerabilityScan",
    "DictionaryBruteForce",
    "DNS_Spoofing",
    "MITM-ArpSpoofing",
    "Backdoor_Malware",
    "XSS",
    "CommandInjection",
    "BrowserHijacking",
    "SqlInjection",
]

# The seven CICIoT2023 categories, used by the heatmap figure.
CATEGORY_OF = {
    "DDoS": lambda k: k.startswith("DDoS-"),
    "DoS": lambda k: k.startswith("DoS-"),
    "Mirai": lambda k: k.startswith("Mirai-"),
    "Reconnaissance": lambda k: k.startswith("Recon-") or k == "VulnerabilityScan",
    "Web": lambda k: k in {"Backdoor_Malware", "BrowserHijacking",
                           "CommandInjection", "SqlInjection", "XSS",
                           "Uploading_Attack"},
    "Spoofing": lambda k: k in {"DNS_Spoofing", "MITM-ArpSpoofing"},
    "Brute Force": lambda k: k == "DictionaryBruteForce",
}

# IVI weights: three benefit terms over three cost terms.
W_AUC, W_ZDR, W_FPR = 0.20, 0.30, 0.15
W_LAT, W_RAM, W_EN = 0.15, 0.10, 0.10


# --------------------------------------------------------------------- load --
def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_all():
    """Read the three JSON files of every solution into one list of dicts."""
    out = []
    for label, folder, prefix in SOLUTIONS:
        base = os.path.join(SOLUTIONS_DIR, folder)
        cloud = _read(os.path.join(base, "results", "cloud", "results_seeds.json"))
        edge = _read(os.path.join(base, "results", "edge",
                                  f"{prefix}_vim4_results.json"))
        train = _read(os.path.join(base, "results", "edge",
                                   f"{prefix}_vim4_training.json"))

        # S2 reports latency per window and per flow; S4 splits preprocessing
        # from the ONNX model. Every other solution has a single batch-1 block.
        lat = edge.get("latency_batch1") or edge["latency"]
        per_sample = (lat.get("latency_mean_ms")
                      or lat.get("latency_per_sample_mean_ms")
                      or lat.get("latency_total_mean_ms"))

        times = cloud["train_times_s"]
        model_path = os.path.join(base, "artifacts", MODEL_SIZE_FILE[label])

        out.append({
            "label": label,
            "folder": folder,
            "cloud": cloud,
            "edge": edge,
            "train": train,
            "mean": cloud["mean_std"],
            "per_category": cloud["per_category_primary"],
            "latency": lat,
            "latency_per_sample_ms": per_sample,
            "cloud_train_s": sum(times.values()) / len(times),
            "n_seeds_cloud": len(times),
            "model_kb": os.path.getsize(model_path) / 1024.0,
            "energy_train_wh": POWER_W * train["train_time_mean_s"] / 3600.0,
            "energy_eval_wh": POWER_W * edge["eval_time_s"] / 3600.0,
        })
    return out


# ------------------------------------------------------------------ helpers --
def _fmt_table(headers, rows, aligns=None):
    """Render a fixed-width text table."""
    cols = list(zip(*([headers] + rows))) if rows else [headers]
    widths = [max(len(str(c)) for c in col) for col in cols]
    aligns = aligns or ["<"] + [">"] * (len(headers) - 1)
    line = "  ".join("-" * w for w in widths)

    def render(cells):
        return "  ".join(f"{str(c):{a}{w}}"
                         for c, a, w in zip(cells, aligns, widths))

    return "\n".join([render(headers), line] + [render(r) for r in rows])


def _tex(cell):
    """Escape the characters that are active in LaTeX and occur in these cells."""
    return str(cell).replace("%", r"\%").replace("_", r"\_")


def _latex(headers, rows):
    spec = "l" + "c" * (len(headers) - 1)
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule",
           " & ".join(rf"\textbf{{{_tex(h)}}}" for h in headers) + r" \\",
           r"\midrule"]
    out += [" & ".join(_tex(c) for c in r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def emit(title, note, headers, rows, latex):
    print(f"\n{title}")
    print("=" * len(title))
    print(_latex(headers, rows) if latex else _fmt_table(headers, rows))
    if note:
        print(f"\n{note}")


def volumetric_mean(per_cat):
    """Unweighted mean ZDR over the 19 volumetric attack types."""
    vals = [v["ZDR"] for k, v in per_cat.items()
            if k.startswith(VOLUMETRIC_PREFIXES)]
    return sum(vals) / len(vals), len(vals)


# ------------------------------------------------------------------- tables --
def table1(data, latex):
    """Overall detection performance (paper Table 1)."""
    headers = ["Solution", "AUC", "ZDR", "F1", "FPR", "Model", "Training"]
    rows = []
    for s in data:
        m = s["mean"]
        rows.append([
            s["label"],
            f"{m['AUC-ROC']['mean'] * 100:.2f}%",
            f"{m['ZDR']['mean'] * 100:.2f}%",
            f"{m['F1-Score']['mean'] * 100:.2f}%",
            f"{m['FPR']['mean'] * 100:.2f}%",
            f"{s['model_kb']:.0f} KB",
            f"{s['cloud_train_s']:,.0f} s" if s["cloud_train_s"] >= 10
            else f"{s['cloud_train_s']:.1f} s",
        ])
    emit("Table 1 - Overall detection performance",
         "Source: results/cloud/results_seeds.json (5 seeds, full test set).\n"
         "Training time is the mean over the 5 Colab runs.",
         headers, rows, latex)


def table2(data, latex):
    """ZDR per attack type (paper Table 2)."""
    headers = ["Attack type"] + [s["label"].split()[0] for s in data]
    rows = []

    vol = [volumetric_mean(s["per_category"]) for s in data]
    n_vol = vol[0][1]
    rows.append([f"DDoS/DoS/Mirai ({n_vol} types)"]
                + [f"{v[0] * 100:.1f}%" for v in vol])
    for key in PERCAT_ROWS:
        rows.append([key.replace("_", " ")]
                    + [f"{s['per_category'][key]['ZDR'] * 100:.1f}%"
                       for s in data])

    worst = min(vol, key=lambda v: v[0])
    idx = vol.index(worst)
    per_type = [v["ZDR"] * 100 for k, v in data[idx]["per_category"].items()
                if k.startswith(VOLUMETRIC_PREFIXES)]
    emit("Table 2 - ZDR (1% FPR) per attack type",
         f"Source: results/cloud/results_seeds.json -> per_category_primary "
         f"(primary seed 42).\nThe volumetric row is the unweighted mean over "
         f"the {n_vol} types; only {data[idx]['label']} falls below 100% there "
         f"(per-type range {min(per_type):.1f}%-{max(per_type):.1f}%).",
         headers, rows, latex)


def table3(data, latex):
    """Inference cost on the VIM4 (paper Table 3)."""
    headers = ["Solution", "Latency/sample (ms)", "P95/P99 (ms)",
               "Throughput (flows/s)", "Avg CPU (%)", "Peak RAM (MB)",
               "Temp (C)"]
    rows = []
    for s in data:
        lat, res = s["latency"], s["edge"]["resources_inference"]
        p95 = lat.get("latency_p95_ms", lat.get("latency_model_p95_ms"))
        p99 = lat.get("latency_p99_ms", lat.get("latency_model_p99_ms"))
        thr = lat.get("throughput_fps", lat.get("throughput_samples_per_s"))
        rows.append([
            s["label"],
            f"{s['latency_per_sample_ms']:.3f}",
            f"{p95:.2f} / {p99:.2f}",
            f"{thr:,.0f}",
            f"{res['cpu_mean_pct']:.0f}",
            f"{res['ram_peak_mb']:,.0f}",
            f"{res['temp_peak_c']:.1f}",
        ])
    s2 = next(s for s in data if s["label"].startswith("S2"))
    s4 = next(s for s in data if s["label"].startswith("S4"))
    emit("Table 3 - Inference cost on the Khadas VIM4",
         "Source: results/edge/*_vim4_results.json.\n"
         "Peak RAM includes the streaming evaluation pipeline, not just the "
         "model.\n"
         f"S2: native unit is the 10-flow window "
         f"({s2['latency']['latency_per_window_mean_ms']:.3f} ms/window); the "
         f"per-flow figure is that value / 10.\n"
         f"S4: total = preprocessing "
         f"{s4['latency']['latency_preproc_mean_ms']:.3f} ms + ONNX model "
         f"{s4['latency']['latency_model_mean_ms']:.3f} ms; the percentiles "
         f"refer to the ONNX model only.",
         headers, rows, latex)


def table4(data, latex):
    """On-device training cost versus the cloud (paper Table 4)."""
    headers = ["Solution", "Seeds", "VIM4", "Cloud (Colab)", "Ratio",
               "Peak RAM"]
    rows = []
    for s in data:
        t = s["train"]
        vim, cloud = t["train_time_mean_s"], s["cloud_train_s"]
        rows.append([
            s["label"],
            t["n_seeds"],
            f"{vim:,.0f} s" if vim >= 10 else f"{vim:.1f} s",
            f"{cloud:,.0f} s" if cloud >= 10 else f"{cloud:.1f} s",
            f"{vim / cloud:.1f}x",
            f"{t['ram_peak_max_mb']:,.0f} MB",
        ])
    emit("Table 4 - On-device training cost versus the cloud",
         "Sources: results/edge/*_vim4_training.json (VIM4) and\n"
         "         results/cloud/results_seeds.json -> train_times_s (Colab).\n"
         "The ratio is the penalty of the ARM CPU with no GPU acceleration.\n"
         "It is computed here from the full-precision times; the paper derives\n"
         "the S5 ratio from the rounded values (1.6 s / 0.6 s = 2.6x).",
         headers, rows, latex)


def table5(data, latex):
    """Estimated energy cost (paper Table 5)."""
    headers = ["Solution", "Training (Wh)", "Evaluation (Wh)"]
    rows = [[s["label"],
             f"{s['energy_train_wh']:.3f}" if s["energy_train_wh"] < 0.01
             else f"{s['energy_train_wh']:.2f}",
             f"{s['energy_eval_wh']:.2f}"] for s in data]
    emit("Table 5 - Estimated energy cost on the VIM4",
         f"E = P * t with P = {POWER_W} W measured on the board.\n"
         "Training time from *_vim4_training.json, evaluation wall time from\n"
         "*_vim4_results.json -> eval_time_s.",
         headers, rows, latex)


def table_ivi(data, latex):
    """IoT Viability Index (paper Fig. IVI)."""
    lat_max = max(s["latency_per_sample_ms"] for s in data)
    ram_max = max(s["edge"]["resources_inference"]["ram_peak_mb"] for s in data)
    en_max = max(s["energy_train_wh"] for s in data)

    headers = ["Solution", "Lat_n", "RAM_n", "En_n", "Benefit", "Cost", "IVI"]
    rows = []
    for s in data:
        m = s["mean"]
        lat_n = s["latency_per_sample_ms"] / lat_max
        ram_n = s["edge"]["resources_inference"]["ram_peak_mb"] / ram_max
        en_n = s["energy_train_wh"] / en_max
        benefit = (W_AUC * m["AUC-ROC"]["mean"] + W_ZDR * m["ZDR"]["mean"]
                   + W_FPR * (1 - m["FPR"]["mean"]))
        cost = W_LAT * lat_n + W_RAM * ram_n + W_EN * en_n
        rows.append([s["label"], f"{lat_n:.3f}", f"{ram_n:.3f}", f"{en_n:.3f}",
                     f"{benefit:.4f}", f"{cost:.4f}", f"{benefit / cost:.2f}"])
    emit("IVI - IoT Viability Index",
         f"IVI = ({W_AUC}*AUC + {W_ZDR}*ZDR + {W_FPR}*(1-FPR)) / "
         f"({W_LAT}*Lat_n + {W_RAM}*RAM_n + {W_EN}*En_n)\n"
         "Each cost term is divided by its maximum across the six solutions, "
         "so the\nindex is comparative and has no upper bound. En_n is the "
         "on-device training\nenergy; the assumed board power cancels out in "
         "the normalization.\nThe paper plots these values rounded to one "
         "decimal (7.0, 3.6, 4.5, 6.6, 1.7, 5.8).",
         headers, rows, latex)


def table_heatmap(data, latex):
    """Mean ZDR per CICIoT2023 category, as plotted in the heatmap figure."""
    headers = ["Category"] + [s["label"].split()[0] for s in data]
    rows = []
    for cat, belongs in CATEGORY_OF.items():
        cells = []
        for s in data:
            vals = [v["ZDR"] for k, v in s["per_category"].items() if belongs(k)]
            cells.append(f"{sum(vals) / len(vals) * 100:.1f}%")
        rows.append([cat] + cells)
    emit("Heatmap - mean ZDR (1% FPR) per category",
         "Unweighted mean over the attack types of each category, from\n"
         "results/cloud/results_seeds.json -> per_category_primary.",
         headers, rows, latex)


TABLES = {
    "1": table1, "2": table2, "3": table3, "4": table4, "5": table5,
    "ivi": table_ivi, "heatmap": table_heatmap,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", choices=sorted(TABLES), action="append",
                    help="print only this table (repeatable); default is all")
    ap.add_argument("--latex", action="store_true",
                    help="emit LaTeX tabular bodies instead of text tables")
    args = ap.parse_args(argv)

    try:
        data = load_all()
    except FileNotFoundError as exc:
        sys.exit(f"missing results file: {exc.filename}\n"
                 f"run this script from the repository root")

    for key in (args.table or list(TABLES)):
        TABLES[key](data, args.latex)
    print()


if __name__ == "__main__":
    main()
