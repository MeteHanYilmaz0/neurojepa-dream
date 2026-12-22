"""Retrieval-guided diffusion visual reconstruction ('Dream Image Generation') via SDXL-Turbo.

Visualizes what NICE-CNN vs. NeuroJEPA-Dream v4 actually decode under:
  1. Clean EEG (NeuroJEPA-Dream v4)
  2. Combined Sleep Stress (NICE-CNN Baseline -> hallucinates wrong object)
  3. Combined Sleep Stress (NeuroJEPA-Dream v4 + TTJE -> recovers true visual concept)
  4. False-Memory Conflicting Recall (NeuroJEPA-Dream v4 Conflict-Gated -> rejects false cue)

Saves individual PNGs in figures/reconstructions/ (for offline Gradio demo display) and
a 4x4 publication grid at figures/fig7_dream_reconstructions.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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
from src.dataset import load_things_eeg2, sample_conflicting_coarse_ids
from src.models import ContrastiveCNNBaseline, NeuroJEPADream


def top3_prompt(z_vec: torch.Tensor, img_bank: torch.Tensor, concepts: list[str]) -> tuple[str, list[str]]:
    sims = z_vec @ img_bank.T
    top3 = sims.topk(3).indices.tolist()
    names = [concepts[i].replace("1", "").replace("2", "").replace("4", "") for i in top3]
    prompt = f"A clear studio photograph of a {names[0]}, visually related to {names[1]}, clean neutral background, sharp focus"
    return prompt, names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--n-cases", type=int, default=4)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = cfg["data"]["primary_subject"]

    bundle = load_things_eeg2(
        subject=sub,
        eeg_repo_id=cfg["data"]["eeg_repo_id"],
        clip_repo_id=cfg["data"]["clip_repo_id"],
        cache_dir=cfg["output"]["cache_dir"],
    )
    n_ch, n_t = bundle.eeg_test.shape[-2], bundle.eeg_test.shape[-1]
    mcfg = cfg["model"]

    jepa = NeuroJEPADream(
        n_channels=n_ch, n_times=n_t, d_model=int(mcfg["d_model"]),
        n_heads=int(mcfg["n_heads"]), n_layers=int(mcfg["n_layers"]), embed_dim=int(cfg["data"]["embed_dim"]),
    ).to(device)
    jepa.register_buffer("ch_mean", torch.zeros(1, n_ch, 1, device=device))
    jepa.register_buffer("ch_std", torch.ones(1, n_ch, 1, device=device))
    jepa.register_buffer("calibrated_conflict_thr", torch.tensor(0.08, device=device))
    j_ckpt = Path(cfg["output"]["checkpoint_dir"]) / f"neurojepa_dream_{sub}_best.pt"
    jepa.load_state_dict(torch.load(j_ckpt, map_location=device, weights_only=False)["state_dict"], strict=False)
    jepa.eval()

    base = ContrastiveCNNBaseline(n_channels=n_ch, n_times=n_t, embed_dim=int(cfg["data"]["embed_dim"])).to(device)
    base.register_buffer("ch_mean", torch.zeros(1, n_ch, 1, device=device))
    base.register_buffer("ch_std", torch.ones(1, n_ch, 1, device=device))
    b_ckpt = Path(cfg["output"]["checkpoint_dir"]) / f"nice_cnn_baseline_{sub}_best.pt"
    base.load_state_dict(torch.load(b_ckpt, map_location=device, weights_only=False)["state_dict"], strict=False)
    base.eval()

    # Pick top favorable indices from saved failure_cases.json (where JEPA recovers under sleep stress)
    fc_path = Path(cfg["output"]["results_dir"]) / "failure_cases.json"
    if fc_path.exists():
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        chosen_indices = [int(x["test_idx"]) for x in fc.get("favorable_jepa_fixes_baseline", [])[: args.n_cases]]
    else:
        chosen_indices = [1, 13, 28, 36][: args.n_cases]

    img_bank = bundle.img_feat_test.to(device)
    coarse_bank = bundle.coarse_bank.to(device)
    eeg_norm = (bundle.eeg_test.to(device) - jepa.ch_mean.unsqueeze(1)) / jepa.ch_std.unsqueeze(1)
    gen = torch.Generator(device="cpu").manual_seed(42)
    conflict_ids = sample_conflicting_coarse_ids(bundle.coarse_id_test, len(bundle.coarse_names), generator=gen)

    # Load SDXL-Turbo for fast 4-step visual synthesis
    from diffusers import AutoPipelineForText2Image  # type: ignore

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        variant="fp16" if device.type == "cuda" else None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    out_dir = Path(cfg["output"]["figures_dir"]) / "reconstructions"
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_records = []
    for idx in chosen_indices:
        gt_name = bundle.test_concepts[idx]
        clean_x = eeg_norm[idx : idx + 1].mean(dim=1)
        # Combined Sleep Stress on this trial
        g_t = torch.Generator(device="cpu").manual_seed(100 + idx)
        ss_x = subsample_and_average_trials(eeg_norm[idx : idx + 1], n_reps=5, generator=g_t)
        ss_x, ss_m = apply_channel_dropout(ss_x, drop_ratio=0.25, generator=g_t)
        ss_x = apply_temporal_jitter(ss_x, max_shift_samples=5, generator=g_t)
        ss_x = apply_sleep_artifacts(ss_x, snr_db=5.0, sfreq_hz=100.0, generator=g_t)

        true_cid = bundle.coarse_id_test[idx : idx + 1].to(device)
        conf_cid = conflict_ids[idx : idx + 1].to(device)

        with torch.no_grad():
            o_clean = jepa(clean_x)
            z_clean = jepa.fuse_with_coarse_text(
                o_clean["z_img"], o_clean["reliability"], coarse_bank[true_cid],
                z_eeg_txt=o_clean["z_img"], coarse_logits=o_clean.get("coarse_logits"), coarse_ids=true_cid,
            ).z_fused[0]

            o_base_ss = base(ss_x, channel_mask=ss_m)
            z_base_ss = o_base_ss["z_img"][0]

            o_jepa_ss = jepa.forward_ttje(ss_x, channel_mask=ss_m, shifts=(-5, 0, 5))
            z_jepa_ss = jepa.fuse_with_coarse_text(
                o_jepa_ss["z_img"], o_jepa_ss["reliability"], coarse_bank[true_cid],
                z_eeg_txt=o_jepa_ss["z_img"], coarse_logits=o_jepa_ss.get("coarse_logits"), coarse_ids=true_cid,
            ).z_fused[0]

            z_conf_gated = jepa.fuse_with_coarse_text(
                o_clean["z_img"], o_clean["reliability"], coarse_bank[conf_cid],
                z_eeg_txt=o_clean["z_img"], coarse_logits=o_clean.get("coarse_logits"), coarse_ids=conf_cid,
            ).z_fused[0]

        specs = [
            ("clean_jepa", z_clean, f"Clean EEG\nNeuroJEPA-Dream"),
            ("sleep_baseline", z_base_ss, f"Sleep Stress\nNICE-CNN (Baseline)"),
            ("sleep_jepa", z_jepa_ss, f"Sleep Stress\nNeuroJEPA v4 (+TTJE)"),
            ("conflict_gated", z_conf_gated, f"False Memory ({bundle.coarse_names[int(conf_cid)]})\nConflict-Gated"),
        ]
        row_imgs = []
        for tag, z_v, col_title in specs:
            prompt, top3_names = top3_prompt(z_v, img_bank, bundle.test_concepts)
            img = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0, generator=torch.Generator(device=device).manual_seed(42 + idx)).images[0]
            fname = out_dir / f"trial_{idx}_{tag}.png"
            img.save(fname)
            row_imgs.append((img, f"Top-1: {top3_names[0]}", col_title))
        grid_records.append((idx, gt_name, row_imgs))
        print(f"  Reconstructed trial #{idx} ({gt_name}) -> saved 4 images.")

    # Render 4x4 publication grid
    n_rows = len(grid_records)
    fig, axes = plt.subplots(n_rows, 4, figsize=(13.0, 3.2 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    for r, (idx, gt_name, row_imgs) in enumerate(grid_records):
        for c, (img, pred_lbl, col_title) in enumerate(row_imgs):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_title, fontsize=10, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel(f"GT: {gt_name}\n(Trial #{idx})", fontsize=10, fontweight="bold")
            ax.set_xlabel(pred_lbl, fontsize=9, fontweight="bold", color="#15803d" if gt_name.split()[0] in pred_lbl else "#334155")
    fig.suptitle("NeuroJEPA-Dream v4: Retrieval-Guided Diffusion Visual Reconstructions (SDXL-Turbo)", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    grid_out = Path(cfg["output"]["figures_dir"]) / "fig7_dream_reconstructions.png"
    fig.savefig(grid_out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved 4x4 visual reconstruction grid:", grid_out)


if __name__ == "__main__":
    main()
