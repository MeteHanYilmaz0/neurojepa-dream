"""Interactive Gradio live demonstration for NeuroJEPA-Dream.

Demonstrates:
  - Typical clean / wearable EEG visual decoding + optional coarse morning recall
  - Degraded / incomplete inputs (missing electrodes, single-trial SNR, jitter, REM EOG/EMG noise)
  - Conflicting verbal recall (false memory detection & conflict-gated protection)
  - Side-by-side comparison of NICE-CNN Baseline vs. NeuroJEPA-Dream
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corruptions import (
    apply_channel_dropout,
    apply_sleep_artifacts,
    apply_temporal_jitter,
    subsample_and_average_trials,
)
from src.dataset import ThingsEEG2Bundle, load_things_eeg2
from src.models import ContrastiveCNNBaseline, NeuroJEPADream


def make_eeg_plot(
    eeg_sample: np.ndarray,
    ch_names: list[str],
    times_s: np.ndarray,
    ch_mask: np.ndarray,
    title: str,
) -> plt.Figure:
    """Plot 17-channel EEG waveforms highlighting active vs. detached channels."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    n_ch = eeg_sample.shape[0]
    offset_step = 3.2
    for c in range(n_ch):
        y = eeg_sample[c] + (n_ch - 1 - c) * offset_step
        is_active = ch_mask[c] > 0.5
        ax.plot(
            times_s * 1000.0,
            y,
            color="#1d4ed8" if is_active else "#dc2626",
            linestyle="-" if is_active else "--",
            linewidth=1.0 if is_active else 0.9,
            alpha=0.9 if is_active else 0.55,
        )
    ax.set_yticks([(n_ch - 1 - c) * offset_step for c in range(n_ch)])
    ax.set_yticklabels(
        [f"{ch} (OFF)" if ch_mask[c] < 0.5 else ch for c, ch in enumerate(ch_names)],
        fontsize=8,
    )
    ax.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Time relative to stimulus onset (ms)", fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    return fig


def build_demo(
    bundle: ThingsEEG2Bundle,
    jepa_model: NeuroJEPADream,
    base_model: ContrastiveCNNBaseline | None,
    device: torch.device,
) -> gr.Blocks:
    ch_mean = jepa_model.ch_mean.to(device)
    ch_std = jepa_model.ch_std.to(device)
    img_bank = bundle.img_feat_test.to(device)
    coarse_bank = bundle.coarse_bank.to(device)
    eeg_test_norm = (bundle.eeg_test.to(device) - ch_mean.unsqueeze(1)) / ch_std.unsqueeze(1)

    recall_choices = ["None (Pure EEG-Only)", "True Coarse Category"] + [
        f"Custom / Conflict: {name}" for name in bundle.coarse_names
    ]

    def run_inference(
        sample_idx: int,
        n_reps: int,
        drop_pct: float,
        jitter_ms: int,
        snr_choice: str,
        recall_mode: str,
        use_ttje: bool,
    ) -> tuple[Any, str, str, str, Any]:
        idx = int(sample_idx)
        gen = torch.Generator(device="cpu").manual_seed(42 + idx)

        # Build corrupted EEG trial [1, C, T]
        raw_trials = eeg_test_norm[idx : idx + 1]  # [1, 80, C, T]
        eeg_in = subsample_and_average_trials(raw_trials, n_reps=int(n_reps), generator=gen)
        eeg_in, ch_mask = apply_channel_dropout(eeg_in, drop_ratio=float(drop_pct) / 100.0, generator=gen)
        if jitter_ms > 0:
            eeg_in = apply_temporal_jitter(eeg_in, max_shift_samples=max(1, int(round(jitter_ms / 10.0))), generator=gen)
        snr_map = {"Clean (No Artifact)": None, "10 dB (Mild REM/EMG)": 10.0, "5 dB (Moderate REM/EMG)": 5.0, "0 dB (Severe REM/EMG)": 0.0}
        snr_val = snr_map[snr_choice]
        if snr_val is not None:
            eeg_in = apply_sleep_artifacts(eeg_in, snr_db=snr_val, sfreq_hz=100.0, generator=gen)

        true_concept = bundle.test_concepts[idx]
        true_coarse_id = int(bundle.coarse_id_test[idx])
        true_coarse_name = bundle.coarse_names[true_coarse_id]

        # Prepare optional coarse text vector
        if recall_mode == "None (Pure EEG-Only)":
            z_coarse = None
            cid_tensor = None
            recall_desc = "None (EEG-only mode)"
        elif recall_mode == "True Coarse Category":
            z_coarse = coarse_bank[true_coarse_id : true_coarse_id + 1]
            cid_tensor = torch.tensor([true_coarse_id], device=device, dtype=torch.long)
            recall_desc = f'"{true_coarse_name}" (Consistent)'
        else:
            chosen_name = recall_mode.replace("Custom / Conflict: ", "")
            cid = bundle.coarse_names.index(chosen_name)
            z_coarse = coarse_bank[cid : cid + 1]
            cid_tensor = torch.tensor([cid], device=device, dtype=torch.long)
            tag = "Consistent" if cid == true_coarse_id else "CONFLICTING (False Memory)"
            recall_desc = f'"{chosen_name}" ({tag})'

        thr_val = float(jepa_model.calibrated_conflict_thr.item())
        with torch.no_grad():
            if use_ttje:
                j_out = jepa_model.forward_ttje(eeg_in, channel_mask=ch_mask, shifts=(-5, 0, 5))
            else:
                j_out = jepa_model(eeg_in, channel_mask=ch_mask)
            fused = jepa_model.fuse_with_coarse_text(
                j_out["z_img"],
                j_out["reliability"],
                z_coarse,
                z_eeg_txt=j_out["z_img"],
                base_text_weight=0.30,
                conflict_threshold=thr_val,
                abstain_threshold=0.35,
                coarse_logits=j_out.get("coarse_logits"),
                coarse_ids=cid_tensor,
            )
            j_sims = (fused.z_fused[0] @ img_bank.T)
            j_top5 = j_sims.topk(5)

            if base_model is not None:
                b_out = base_model(eeg_in, channel_mask=ch_mask)
                b_z = b_out["z_img"] if z_coarse is None else F.normalize(0.70 * b_out["z_img"] + 0.30 * z_coarse, dim=-1)
                b_top5 = (b_z[0] @ img_bank.T).topk(5)
                base_lines = "\n".join(
                    f"{rank+1}. **{bundle.test_concepts[int(k)]}** (sim={float(v):.3f})"
                    + (" ✅" if int(k) == idx else "")
                    for rank, (k, v) in enumerate(zip(b_top5.indices, b_top5.values))
                )
            else:
                base_lines = "*Baseline checkpoint not loaded.*"

        jepa_lines = "\n".join(
            f"{rank+1}. **{bundle.test_concepts[int(k)]}** (sim={float(v):.3f})"
            + (" ✅" if int(k) == idx else "")
            for rank, (k, v) in enumerate(zip(j_top5.indices, j_top5.values))
        )

        rel_val = float(fused.reliability[0].item())
        cons_val = float(fused.consistency[0].item())
        if bool(fused.should_abstain[0].item()):
            status = (
                f"### 🛑 LOW EEG SIGNAL QUALITY — ABSTAINED\n"
                f"- **Reliability Score:** `{rel_val:.2f}` (< 0.35 threshold) | **Active Electrodes:** `{int(ch_mask.sum().item())}/{ch_mask.shape[1]}`\n"
                f"- System warns that electrode contact / REM artifacts are too severe for trustworthy reconstruction."
            )
        elif bool(fused.is_conflict[0].item()):
            status = (
                f"### ⚠️ CROSS-MODAL NEURAL–VERBAL CONFLICT DETECTED!\n"
                f"- **EEG Reliability:** `{rel_val:.2f}` | **EEG↔Text Consistency:** `{cons_val:.3f}` (< `{thr_val:.3f}` calibrated threshold)\n"
                f"- **Action:** Conflict gate rejected false-memory recall (`w_text = 0.00`) and preserved EEG decoding!"
            )
        else:
            status = (
                f"### ✅ RELIABLE & CONSISTENT DECODING\n"
                f"- **EEG Reliability:** `{rel_val:.2f}` | **EEG↔Text Consistency:** `{cons_val:.3f}` | **Applied Text Weight:** `{float(fused.text_weight[0].item()):.2f}`"
            )

        status += f"\n- **Ground Truth Target:** `{true_concept}` (Coarse: `{true_coarse_name}`) | **Provided Recall:** {recall_desc}"

        fig = make_eeg_plot(
            eeg_in[0].cpu().numpy(),
            bundle.ch_names,
            bundle.times,
            ch_mask[0].cpu().numpy(),
            title=f"EEG Input (Trial #{idx}: {true_concept} | Reps={n_reps}, Drop={int(drop_pct)}%, Jitter={jitter_ms}ms)",
        )
        # Pick pre-rendered SDXL-Turbo dream reconstruction if cached for this trial
        recon_dir = PROJECT_ROOT / "figures" / "reconstructions"
        is_degraded = (drop_pct > 0) or (jitter_ms > 0) or (snr_val is not None) or (n_reps < 20)
        if bool(fused.is_conflict[0].item()):
            cand = recon_dir / f"trial_{idx}_conflict_gated.png"
        elif is_degraded:
            cand = recon_dir / f"trial_{idx}_sleep_jepa.png"
        else:
            cand = recon_dir / f"trial_{idx}_clean_jepa.png"
        recon_img = str(cand) if cand.exists() else (str(PROJECT_ROOT / "figures" / "fig7_dream_reconstructions.png") if (PROJECT_ROOT / "figures" / "fig7_dream_reconstructions.png").exists() else None)
        return fig, status, jepa_lines, base_lines, recon_img

    with gr.Blocks(title="NeuroJEPA-Dream Live Demo") as demo:
        gr.Markdown(
            "# NeuroJEPA-Dream: Corruption-Resilient & Conflict-Aware Neural Visual Decoding\n"
            "Test **clean lab EEG** vs. **sleep/wearable degradations** (missing electrodes, single-trial SNR, "
            "temporal jitter, REM/EMG artifacts) and **conflicting morning verbal recall**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                sample_idx = gr.Slider(0, len(bundle.test_concepts) - 1, value=1, step=1, label="Zero-Shot Test Trial Index (0–199)")
                n_reps = gr.Slider(1, 80, value=80, step=1, label="Averaged EEG Repetitions (80 = Lab, 1 = Single-Trial Dream)")
                drop_pct = gr.Slider(0, 50, value=0, step=5, label="Detached / Missing Electrodes (%)")
                jitter_ms = gr.Slider(0, 100, value=0, step=10, label="Temporal Onset Jitter (+/- ms)")
                snr_choice = gr.Dropdown(
                    ["Clean (No Artifact)", "10 dB (Mild REM/EMG)", "5 dB (Moderate REM/EMG)", "0 dB (Severe REM/EMG)"],
                    value="Clean (No Artifact)",
                    label="REM EOG + EMG Artifact Severity",
                )
                recall_mode = gr.Dropdown(recall_choices, value="True Coarse Category", label="Morning Coarse Text Recall (Modality 2)")
                use_ttje = gr.Checkbox(value=True, label="Enable v4 Test-Time Jitter Ensembling (TTJE)")
                run_btn = gr.Button("Decode Brain Signal", variant="primary")
            with gr.Column(scale=2):
                eeg_plot = gr.Plot(label="17-Channel Visual-Cortex EEG")
                status_md = gr.Markdown()
                with gr.Row():
                    jepa_md = gr.Markdown(label="NeuroJEPA-Dream v4 Top-5")
                    base_md = gr.Markdown(label="NICE-CNN Baseline Top-5")
                recon_out = gr.Image(label="SDXL-Turbo Visual Reconstruction (Cached / Gallery)", type="filepath")

        run_btn.click(
            fn=run_inference,
            inputs=[sample_idx, n_reps, drop_pct, jitter_ms, snr_choice, recall_mode, use_ttje],
            outputs=[eeg_plot, status_md, jepa_md, base_md, recon_out],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch NeuroJEPA-Dream Gradio Demo.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--jepa-ckpt", type=Path, default=Path("checkpoints/neurojepa_dream_sub-08_best.pt"))
    parser.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/nice_cnn_baseline_sub-08_best.pt"))
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = cfg["data"]["primary_subject"]
    bundle = load_things_eeg2(
        subject=sub,
        eeg_repo_id=cfg["data"]["eeg_repo_id"],
        clip_repo_id=cfg["data"]["clip_repo_id"],
        cache_dir=cfg["output"]["cache_dir"],
    )

    mcfg = cfg["model"]
    n_ch, n_t = bundle.eeg_test.shape[-2], bundle.eeg_test.shape[-1]
    jepa_model = NeuroJEPADream(
        n_channels=n_ch,
        n_times=n_t,
        d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg["n_heads"]),
        n_layers=int(mcfg["n_layers"]),
        embed_dim=int(cfg["data"]["embed_dim"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)
    jepa_model.register_buffer("ch_mean", torch.zeros(1, n_ch, 1, device=device))
    jepa_model.register_buffer("ch_std", torch.ones(1, n_ch, 1, device=device))
    jepa_model.register_buffer("calibrated_conflict_thr", torch.tensor(0.08, device=device))

    if args.jepa_ckpt.exists():
        blob = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
        jepa_model.load_state_dict(blob["state_dict"], strict=False)
    else:
        print(f"[WARNING] Checkpoint {args.jepa_ckpt} not found. Running with untrained weights for UI preview.")
    jepa_model.eval()

    base_model = None
    if args.base_ckpt.exists():
        base_model = ContrastiveCNNBaseline(n_channels=n_ch, n_times=n_t, embed_dim=int(cfg["data"]["embed_dim"])).to(device)
        base_model.register_buffer("ch_mean", torch.zeros(1, n_ch, 1, device=device))
        base_model.register_buffer("ch_std", torch.ones(1, n_ch, 1, device=device))
        b_blob = torch.load(args.base_ckpt, map_location=device, weights_only=False)
        base_model.load_state_dict(b_blob["state_dict"])
        base_model.eval()

    demo = build_demo(bundle, jepa_model, base_model, device)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
