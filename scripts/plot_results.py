"""Generate publication-quality figures for NeuroJEPA-Dream from results CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABELS = {
    "coarse_text_only": "Coarse Text Only (Unimodal)",
    "linear_baseline": "Linear EEG (Reference)",
    "nice_cnn_baseline": "NICE-Style CNN (Baseline)",
    "jepa_no_mask": "Transformer (No JEPA Mask)",
    "jepa_vision_only": "JEPA-EEG (Vision-Only)",
    "neurojepa_dream": "NeuroJEPA-Dream (Proposed)",
}

MODEL_COLORS = {
    "coarse_text_only": "#94a3b8",
    "linear_baseline": "#64748b",
    "nice_cnn_baseline": "#2563eb",
    "jepa_no_mask": "#f59e0b",
    "jepa_vision_only": "#10b981",
    "neurojepa_dream": "#dc2626",
}


def plot_unimodal_vs_multimodal(df: pd.DataFrame, out_dir: Path) -> None:
    entries = [
        ("Coarse Text\n(Unimodal)", "coarse_text_only", "text_only"),
        ("Linear EEG\n(Reference)", "linear_baseline", "eeg_only"),
        ("NICE-CNN\n(Baseline)", "nice_cnn_baseline", "eeg_only"),
        ("No-JEPA\n(Ablation)", "jepa_no_mask", "eeg_only"),
        ("JEPA Vision\n(Ablation)", "jepa_vision_only", "eeg_only"),
        ("NeuroJEPA\n(EEG-Only)", "neurojepa_dream", "eeg_only"),
        ("NeuroJEPA\n(EEG+Text)", "neurojepa_dream", "eeg_plus_coarse_gated"),
    ]
    labels, top1s, top1_err, top5s, top5_err = [], [], [], [], []
    for lbl, m, cond in entries:
        row = df[(df["model"] == m) & (df["condition"] == cond)]
        if row.empty:
            continue
        labels.append(lbl)
        top1s.append(float(row["top1_mean"].iloc[0]) * 100.0)
        top1_err.append(float(row["top1_std"].iloc[0]) * 100.0)
        top5s.append(float(row["top5_mean"].iloc[0]) * 100.0)
        top5_err.append(float(row["top5_std"].iloc[0]) * 100.0)

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(x - w / 2, top1s, w, yerr=top1_err, capsize=3, label="200-Way Top-1 (%)", color="#1d4ed8", alpha=0.9)
    ax.bar(x + w / 2, top5s, w, yerr=top5_err, capsize=3, label="200-Way Top-5 (%)", color="#dc2626", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Zero-Shot Retrieval Accuracy (%)", fontsize=11)
    ax.set_title("Unimodal Baselines, Ablations, and Multimodal NeuroJEPA-Dream (Clean EEG)", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_unimodal_vs_multimodal.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sleep_corruption_curves(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    models = ["linear_baseline", "nice_cnn_baseline", "jepa_no_mask", "neurojepa_dream"]

    panels = [
        (
            axes[0, 0],
            "Missing / Detached Electrodes",
            "Dropped Channels (%)",
            [("eeg_only", 0), ("drop_25pct", 25), ("drop_50pct", 50)],
        ),
        (
            axes[0, 1],
            "Low-SNR Trial Sub-Averaging (Single-Trial)",
            "Averaged Trial Repetitions (80 -> 1)",
            [("eeg_only", 80), ("reps_20", 20), ("reps_5", 5), ("reps_1", 1)],
        ),
        (
            axes[1, 0],
            "Temporal Onset Jitter (Dream Unaligned Start)",
            "Max Onset Shift (+/- ms)",
            [("eeg_only", 0), ("jitter_50ms", 50), ("jitter_100ms", 100)],
        ),
        (
            axes[1, 1],
            "REM EOG + EMG Physiological Artifacts",
            "Signal-to-Noise Ratio (dB)",
            [("eeg_only", 25), ("snr_10dB", 10), ("snr_5dB", 5), ("snr_0dB", 0)],
        ),
    ]

    for ax, title, xlabel, cond_points in panels:
        for m in models:
            xs, ys, errs = [], [], []
            for cond, xval in cond_points:
                row = df[(df["model"] == m) & (df["condition"] == cond)]
                if row.empty:
                    continue
                xs.append(xval)
                ys.append(float(row["top5_mean"].iloc[0]) * 100.0)
                errs.append(float(row["top5_std"].iloc[0]) * 100.0)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=errs,
                    label=MODEL_LABELS[m],
                    color=MODEL_COLORS[m],
                    marker="o" if m != "neurojepa_dream" else "*",
                    markersize=8 if m == "neurojepa_dream" else 5.5,
                    linewidth=2.3 if m == "neurojepa_dream" else 1.5,
                    capsize=3,
                )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("200-Way Top-5 Accuracy (%)", fontsize=10)
        if "SNR" in xlabel or "Repetitions" in xlabel:
            ax.invert_xaxis()
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_sleep_corruption_curves.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_conflict_resilience(df: pd.DataFrame, out_dir: Path) -> None:
    conds = [
        ("EEG Only\n(No Text)", "eeg_only"),
        ("True Recall\n(Naive Fusion)", "eeg_plus_coarse_naive"),
        ("True Recall\n(Conflict-Gated)", "eeg_plus_coarse_gated"),
        ("Conflicting Recall\n(Naive Fusion)", "eeg_plus_conflict_naive"),
        ("Conflicting Recall\n(Conflict-Gated)", "eeg_plus_conflict_gated"),
    ]
    sub = df[df["model"] == "neurojepa_dream"]
    labels, top1s, top5s = [], [], []
    for lbl, c in conds:
        row = sub[sub["condition"] == c]
        if row.empty:
            continue
        labels.append(lbl)
        top1s.append(float(row["top1_mean"].iloc[0]) * 100.0)
        top5s.append(float(row["top5_mean"].iloc[0]) * 100.0)

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.bar(x - w / 2, top1s, w, label="Top-1 (%)", color="#1d4ed8", alpha=0.9)
    ax.bar(x + w / 2, top5s, w, label="Top-5 (%)", color="#dc2626", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("200-Way Retrieval Accuracy (%)", fontsize=10.5)
    ax.set_title("Conflicting Verbal Recall (False Memory): Naive Fusion vs. Conflict-Aware Gate", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_conflict_resilience.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_efficiency_and_diagnostics(df: pd.DataFrame, df_res: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    models = ["linear_baseline", "nice_cnn_baseline", "jepa_no_mask", "jepa_vision_only", "neurojepa_dream"]

    offsets = {
        "linear_baseline": (6, 4),
        "nice_cnn_baseline": (6, 4),
        "jepa_no_mask": (-68, 8),
        "jepa_vision_only": (-95, -14),
        "neurojepa_dream": (-88, 8),
    }
    for m in models:
        r_res = df_res[df_res["model"] == m]
        r_slp = df[(df["model"] == m) & (df["condition"] == "sleep_stress_eeg_only")]
        if r_res.empty or r_slp.empty:
            continue
        lat = float(r_res["latency_ms_mean"].iloc[0])
        top5 = float(r_slp["top5_mean"].iloc[0]) * 100.0
        ax1.scatter(lat, top5, s=140 if m == "neurojepa_dream" else 75, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        dx, dy = offsets.get(m, (5, 4))
        ax1.annotate(m.replace("_", " "), (lat, top5), xytext=(dx, dy), textcoords="offset points", fontsize=8)

    ax1.set_title("Combined Sleep-Stress Top-5 vs. Latency", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Inference Latency (ms / sample)", fontsize=10)
    ax1.set_ylabel("Combined Sleep-Stress Top-5 (%)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.8, loc="center left")

    m_labels, conf_aucs, corr_aucs = [], [], []
    for m in models:
        r_res = df_res[df_res["model"] == m]
        if r_res.empty:
            continue
        m_labels.append(m.replace("_", "\n"))
        conf_aucs.append(float(r_res["conflict_auroc_mean"].iloc[0]) * 100.0)
        corr_aucs.append(float(r_res["corruption_auroc_mean"].iloc[0]) * 100.0)

    x = np.arange(len(m_labels))
    w = 0.35
    ax2.bar(x - w / 2, conf_aucs, w, label="Conflict Detection AUROC (%)", color="#0284c7")
    ax2.bar(x + w / 2, corr_aucs, w, label="Corruption Detection AUROC (%)", color="#ea580c")
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylim(40, 105)
    ax2.set_ylabel("AUROC (%)", fontsize=10)
    ax2.set_title("Self-Monitoring: Conflict & Signal Corruption Detection", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_efficiency_and_diagnostics.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot NeuroJEPA-Dream results.")
    parser.add_argument("--summary", type=Path, default=Path("results/summary_table.csv"))
    parser.add_argument("--resources", type=Path, default=Path("results/resource_and_diagnostics.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary)
    df_res = pd.read_csv(args.resources)
    plot_unimodal_vs_multimodal(df, args.out_dir)
    plot_sleep_corruption_curves(df, args.out_dir)
    plot_conflict_resilience(df, args.out_dir)
    plot_efficiency_and_diagnostics(df, df_res, args.out_dir)
    print(f"Saved 4 figures (PNG + PDF) to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
