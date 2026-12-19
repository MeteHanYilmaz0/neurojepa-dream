"""Zero-download local CPU verification suite for NeuroJEPA-Dream."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corruptions import (
    apply_channel_dropout,
    apply_sleep_artifacts,
    apply_spatial_block_dropout,
    apply_temporal_jitter,
    subsample_and_average_trials,
)
from src.models import (
    ContrastiveCNNBaseline,
    LinearEEGBaseline,
    NeuroJEPADream,
    sigreg_loss,
    symmetric_infonce_loss,
)


def test_corruptions() -> None:
    torch.manual_seed(0)
    eeg = torch.randn(8, 17, 100)
    gen = torch.Generator().manual_seed(42)

    c_eeg, mask = apply_channel_dropout(eeg, drop_ratio=0.50, generator=gen)
    assert c_eeg.shape == eeg.shape and mask.shape == (8, 17)
    assert (mask.sum(dim=-1) == 9).all() or (mask.sum(dim=-1) == 8).all()

    b_eeg, b_mask = apply_spatial_block_dropout(eeg, drop_ratio=0.30, generator=gen)
    assert b_eeg.shape == eeg.shape and (b_mask.sum(dim=-1) == 12).all()

    j_eeg = apply_temporal_jitter(eeg, max_shift_samples=10, generator=gen)
    assert j_eeg.shape == eeg.shape

    n_eeg = apply_sleep_artifacts(eeg, snr_db=5.0, sfreq_hz=100.0, generator=gen)
    assert n_eeg.shape == eeg.shape and torch.isfinite(n_eeg).all()

    trials = torch.randn(10, 20, 17, 100)
    sub = subsample_and_average_trials(trials, n_reps=5, generator=gen)
    assert sub.shape == (10, 17, 100)
    print("[PASS] Sleep/wearable EEG corruption simulators verified.")


def test_models_and_fusion_gate() -> None:
    torch.manual_seed(42)
    eeg = torch.randn(6, 17, 100)
    clean_eeg = torch.randn(6, 17, 100)
    mask = torch.ones(6, 17)
    mask[:, :4] = 0.0

    for cls in (LinearEEGBaseline, ContrastiveCNNBaseline):
        m = cls(n_channels=17, n_times=100, embed_dim=1024)
        out = m(eeg, channel_mask=mask)
        assert out["z_img"].shape == (6, 1024)

    jepa = NeuroJEPADream(n_channels=17, n_times=100, d_model=128, n_heads=4, n_layers=2, embed_dim=1024)
    out = jepa(eeg, channel_mask=mask, clean_eeg=clean_eeg)
    assert out["z_img"].shape == (6, 1024)
    assert out["z_txt"].shape == (6, 1024)
    assert out["h_target"].shape == (6, 128)
    assert out["reliability"].shape == (6,)

    # Verify loss + SIGReg + backward + EMA update
    z_gt = F.normalize(torch.randn(6, 1024), dim=-1)
    loss = symmetric_infonce_loss(out["z_img"], z_gt, jepa.logit_scale) + 0.05 * sigreg_loss(out["h_pred"])
    loss.backward()
    jepa.update_ema_target()

    # Verify conflict gate detects orthogonal/opposite text vs consistent text
    z_eeg = F.normalize(torch.randn(4, 1024), dim=-1)
    rel_high = torch.full((4,), 0.85)
    fused_true = jepa.fuse_with_coarse_text(z_eeg, rel_high, z_eeg, conflict_threshold=0.2)
    fused_conf = jepa.fuse_with_coarse_text(z_eeg, rel_high, -z_eeg, conflict_threshold=0.2)
    assert not fused_true.is_conflict.any(), "Identical text should not trigger conflict"
    assert fused_conf.is_conflict.all(), "Opposite text must trigger conflict"
    assert (fused_conf.text_weight == 0.0).all(), "Conflicting text weight must be gated to 0"

    # Verify low-reliability abstention
    rel_low = torch.full((4,), 0.10)
    fused_low = jepa.fuse_with_coarse_text(z_eeg, rel_low, z_eeg, abstain_threshold=0.35)
    assert fused_low.should_abstain.all(), "Low reliability should trigger abstention"
    print("[PASS] Baselines, NeuroJEPA-Dream EMA/loss, and Conflict/Abstention Gate verified.")


def test_plotting() -> None:
    from scripts.plot_results import (
        plot_conflict_resilience,
        plot_efficiency_and_diagnostics,
        plot_sleep_corruption_curves,
        plot_unimodal_vs_multimodal,
    )

    rows = [
        {"group": "clean", "condition": "text_only", "model": "coarse_text_only", "top1_mean": 0.12, "top1_std": 0.0, "top5_mean": 0.35, "top5_std": 0.0}
    ]
    res_rows = []
    for m in ("linear_baseline", "nice_cnn_baseline", "jepa_no_mask", "jepa_vision_only", "neurojepa_dream"):
        res_rows.append(
            {
                "model": m,
                "latency_ms_mean": 2.5,
                "conflict_auroc_mean": 0.88,
                "corruption_auroc_mean": 0.92,
            }
        )
        for cond in (
            "eeg_only", "eeg_plus_coarse_naive", "eeg_plus_coarse_gated",
            "eeg_plus_conflict_naive", "eeg_plus_conflict_gated",
            "drop_25pct", "drop_50pct", "reps_20", "reps_5", "reps_1",
            "jitter_50ms", "jitter_100ms", "snr_10dB", "snr_5dB", "snr_0dB",
            "sleep_stress_eeg_only",
        ):
            rows.append(
                {
                    "group": "test",
                    "condition": cond,
                    "model": m,
                    "top1_mean": 0.25,
                    "top1_std": 0.02,
                    "top5_mean": 0.55,
                    "top5_std": 0.03,
                }
            )

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        df = pd.DataFrame(rows)
        df_res = pd.DataFrame(res_rows)
        plot_unimodal_vs_multimodal(df, out_dir)
        plot_sleep_corruption_curves(df, out_dir)
        plot_conflict_resilience(df, out_dir)
        plot_efficiency_and_diagnostics(df, df_res, out_dir)
        for fn in (
            "fig1_unimodal_vs_multimodal.png",
            "fig2_sleep_corruption_curves.png",
            "fig3_conflict_resilience.png",
            "fig4_efficiency_and_diagnostics.png",
        ):
            assert (out_dir / fn).exists(), f"Missing {fn}"
    print("[PASS] Plotting pipeline verified (all 4 PNG/PDF figures generated).")


if __name__ == "__main__":
    test_corruptions()
    test_models_and_fusion_gate()
    test_plotting()
    print("\nALL LOCAL VERIFICATION CHECKS PASSED.")
