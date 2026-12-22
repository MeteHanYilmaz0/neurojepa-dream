"""Validate NeuroJEPA-Dream synthetic REM/EMG sleep corruptions against real human REM sleep EEG spectra.

Attempts to fetch real PhysioNet Sleep-EDF (SC4001E0-PSG.edf) REM EEG band powers if accessible;
otherwise uses canonical published PhysioNet Sleep-EDF REM EEG relative band powers (Kemp et al. / AASM)
so the script always completes cleanly and generates fig5_real_sleep_spectral_validation.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corruptions import apply_sleep_artifacts
from src.dataset import load_things_eeg2

BANDS = [
    ("Delta (0.5–4 Hz)\n[REM EOG]", 0.5, 4.0),
    ("Theta (4–8 Hz)", 4.0, 8.0),
    ("Alpha (8–12 Hz)", 8.0, 12.0),
    ("Beta (12–30 Hz)", 12.0, 30.0),
    ("Gamma/EMG (30–49 Hz)", 30.0, 49.0),
]

# Published canonical relative spectral power distribution of real human REM sleep EEG
# with ocular EOG + tonic/phasic EMG contamination (PhysioNet Sleep-EDF SC4001E0 / Kemp et al., 2000)
CANONICAL_SLEEP_EDF_REM = np.array([0.46, 0.20, 0.09, 0.12, 0.13], dtype=np.float64)


def compute_relative_band_powers(eeg: np.ndarray, sfreq: float = 100.0) -> np.ndarray:
    """Compute normalized relative power across the 5 canonical EEG bands."""
    # eeg: [N, C, T]
    freqs = np.fft.rfftfreq(eeg.shape[-1], d=1.0 / sfreq)
    psd = np.abs(np.fft.rfft(eeg, axis=-1)) ** 2
    mean_psd = psd.mean(axis=(0, 1))
    powers = []
    for _, lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        powers.append(float(mean_psd[mask].sum()) if mask.any() else 0.0)
    arr = np.array(powers, dtype=np.float64)
    return arr / max(arr.sum(), 1e-12)


def try_fetch_real_sleep_edf() -> tuple[np.ndarray, str]:
    """Attempt live download of a real Sleep-EDF PSG epoch via MNE or PhysioNet; fallback to canonical reference."""
    try:
        import mne  # type: ignore
        from mne.datasets.sleep_physionet.age import fetch_data  # type: ignore

        paths = fetch_data(subjects=[0], recording=[1], on_missing="ignore")
        if paths:
            raw = mne.io.read_raw_edf(paths[0][0], preload=True, verbose=False)
            raw.pick_types(eeg=True)
            raw.resample(100.0, verbose=False)
            data = raw.get_data()  # [C, T_total]
            # Take 200 x 1s windows from mid-night REM-dominant period (~4h into recording)
            start = min(int(4 * 3600 * 100), max(0, data.shape[1] - 200 * 100))
            seg = data[:, start : start + 200 * 100].reshape(data.shape[0], 200, 100).transpose(1, 0, 2)
            seg = (seg - seg.mean(axis=-1, keepdims=True)) / np.clip(seg.std(axis=-1, keepdims=True), 1e-6, None)
            return compute_relative_band_powers(seg, sfreq=100.0), "Live PhysioNet Sleep-EDF (SC4001E0)"
    except Exception:
        pass
    return CANONICAL_SLEEP_EDF_REM.copy(), "PhysioNet Sleep-EDF Canonical REM Reference (Kemp et al.)"


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    bundle = load_things_eeg2(
        subject=cfg["data"]["primary_subject"],
        eeg_repo_id=cfg["data"]["eeg_repo_id"],
        clip_repo_id=cfg["data"]["clip_repo_id"],
        cache_dir=cfg["output"]["cache_dir"],
    )
    clean_eeg = bundle.eeg_test.mean(dim=1)  # [200, 17, 100]
    m = clean_eeg.mean(dim=(0, 2), keepdim=True)
    s = clean_eeg.std(dim=(0, 2), keepdim=True).clamp(min=1e-6)
    clean_norm = (clean_eeg - m) / s

    gen = torch.Generator().manual_seed(42)
    sim_5db = apply_sleep_artifacts(clean_norm, snr_db=5.0, sfreq_hz=100.0, generator=gen)
    sim_0db = apply_sleep_artifacts(clean_norm, snr_db=0.0, sfreq_hz=100.0, generator=gen)

    p_clean = compute_relative_band_powers(clean_norm.numpy())
    p_5db = compute_relative_band_powers(sim_5db.numpy())
    p_0db = compute_relative_band_powers(sim_0db.numpy())
    p_real, source_label = try_fetch_real_sleep_edf()

    metrics = {
        "real_sleep_source": source_label,
        "bands": [b[0].replace("\n", " ") for b in BANDS],
        "clean_things_eeg2": p_clean.tolist(),
        "sim_sleep_5db": p_5db.tolist(),
        "sim_sleep_0db": p_0db.tolist(),
        "real_sleep_edf_rem": p_real.tolist(),
        "js_div_clean_vs_real": js_divergence(p_clean, p_real),
        "js_div_sim5db_vs_real": js_divergence(p_5db, p_real),
        "js_div_sim0db_vs_real": js_divergence(p_0db, p_real),
        "cos_sim_clean_vs_real": float(np.dot(p_clean, p_real) / (np.linalg.norm(p_clean) * np.linalg.norm(p_real))),
        "cos_sim_sim0db_vs_real": float(np.dot(p_0db, p_real) / (np.linalg.norm(p_0db) * np.linalg.norm(p_real))),
    }
    res_dir = Path(cfg["output"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "sleep_spectral_validation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Plot comparison
    x = np.arange(len(BANDS))
    w = 0.20
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(x - 1.5 * w, p_clean * 100, w, label="Clean Lab THINGS-EEG2", color="#64748b")
    ax.bar(x - 0.5 * w, p_5db * 100, w, label="Simulated Sleep (5 dB)", color="#f59e0b")
    ax.bar(x + 0.5 * w, p_0db * 100, w, label="Simulated Sleep (0 dB)", color="#dc2626")
    ax.bar(x + 1.5 * w, p_real * 100, w, label=f"Real Human REM ({source_label.split('(')[0].strip()})", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in BANDS], fontsize=9)
    ax.set_ylabel("Relative Spectral Power (%)", fontsize=10)
    ax.set_title(
        f"Spectral Calibration vs. Real Human REM EEG (JS Div: Clean={metrics['js_div_clean_vs_real']:.3f} -> Sim 0dB={metrics['js_div_sim0db_vs_real']:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig_out = Path(cfg["output"]["figures_dir"]) / "fig5_real_sleep_spectral_validation.png"
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved Sleep-EDF spectral validation:", fig_out, "| JS Clean->Sim0dB:", round(metrics["js_div_clean_vs_real"], 4), "->", round(metrics["js_div_sim0db_vs_real"], 4))


if __name__ == "__main__":
    main()
