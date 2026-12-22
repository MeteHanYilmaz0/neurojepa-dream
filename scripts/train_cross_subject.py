"""Leave-One-Subject-Out (LOSO) 10-Subject Cross-Subject Transfer for NeuroJEPA-Dream v4.

Trains on 9 THINGS-EEG2 subjects (sub-01..07, sub-09, sub-10; ~148,860 EEG-image pairs)
and evaluates ZERO-SHOT on the completely unseen 10th subject (sub-08) under clean,
missing-electrode, and combined sleep-stress conditions.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml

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
from src.dataset import load_things_eeg2, sample_conflicting_coarse_ids
from src.models import (
    ContrastiveCNNBaseline,
    NeuroJEPADream,
    compute_eeg_signal_stats,
    sigreg_loss,
    symmetric_infonce_loss,
)

ALL_SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]


def retrieval_metrics(z_pred: torch.Tensor, z_bank: torch.Tensor) -> dict[str, float]:
    z_p = F.normalize(z_pred.float(), dim=-1)
    z_b = F.normalize(z_bank.float(), dim=-1)
    sims = z_p @ z_b.T
    targets = torch.arange(z_p.shape[0], device=z_p.device)
    top1 = (sims.argmax(dim=-1) == targets).float().mean().item()
    top5 = (sims.topk(5, dim=-1).indices == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
    cos_sim = sims.diag().mean().item()
    return {"top1": top1, "top5": top5, "cos_sim": cos_sim}


def load_nine_subject_pool(
    train_subjects: list[str],
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load 9 subjects memory-safely as float16 per-subject standardized tensors (~500 MB RAM total)."""
    eeg_list, img_list, txt_list, cid_list = [], [], [], []
    for sub in train_subjects:
        print(f"  [LOSO Pool] Loading {sub}...")
        b = load_things_eeg2(
            subject=sub,
            eeg_repo_id=cfg["data"]["eeg_repo_id"],
            clip_repo_id=cfg["data"]["clip_repo_id"],
            cache_dir=cfg["output"]["cache_dir"],
        )
        # Average 4 training reps per concept and z-score per subject (prevents subject amplitude shift)
        eeg_avg = b.eeg_train.mean(dim=1)  # [16540, 17, 100]
        m = eeg_avg.mean(dim=(0, 2), keepdim=True)
        s = eeg_avg.std(dim=(0, 2), keepdim=True).clamp(min=1e-6)
        eeg_norm = ((eeg_avg - m) / s).to(torch.float16)

        eeg_list.append(eeg_norm)
        img_list.append(b.img_feat_train.to(torch.float16))
        txt_list.append(b.txt_feat_train.to(torch.float16))
        cid_list.append(b.coarse_id_train.to(torch.int16))
        del b, eeg_avg, eeg_norm
        gc.collect()

    return (
        torch.cat(eeg_list, dim=0),
        torch.cat(img_list, dim=0),
        torch.cat(txt_list, dim=0),
        torch.cat(cid_list, dim=0),
    )


def train_loso_model(
    model_name: str,
    eeg_pool: torch.Tensor,
    img_pool: torch.Tensor,
    txt_pool: torch.Tensor,
    cid_pool: torch.Tensor,
    cfg: dict[str, Any],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 512,
    seed: int = 42,
) -> tuple[nn.Module, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_ch, n_t = eeg_pool.shape[1], eeg_pool.shape[2]
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    sfreq = float(cfg["data"]["sfreq_hz"])

    if model_name == "nice_cnn_cross_subject":
        model: nn.Module = ContrastiveCNNBaseline(n_channels=n_ch, n_times=n_t, embed_dim=int(cfg["data"]["embed_dim"]))
    else:
        model = NeuroJEPADream(
            n_channels=n_ch,
            n_times=n_t,
            d_model=int(mcfg["d_model"]),
            n_heads=int(mcfg["n_heads"]),
            n_layers=int(mcfg["n_layers"]),
            embed_dim=int(cfg["data"]["embed_dim"]),
            dropout=float(mcfg["dropout"]),
            ema_decay=float(mcfg["ema_decay"]),
            use_jepa_predictor=True,
            use_text_head=True,
        )
    model = model.to(device)
    is_jepa = isinstance(model, NeuroJEPADream)

    ds = TensorDataset(eeg_pool, img_pool, txt_pool, cid_pool)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    logit_scale_fixed = torch.tensor(np.log(1.0 / float(mcfg["temperature"])), device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed + 2026)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for eeg_b, img_b, txt_b, cid_b in loader:
            clean_eeg = eeg_b.to(device, dtype=torch.float32)
            z_img_gt = img_b.to(device, dtype=torch.float32)
            z_txt_gt = txt_b.to(device, dtype=torch.float32)
            cid_gt = cid_b.to(device, dtype=torch.long)
            bsz = clean_eeg.shape[0]
            ch_mask = torch.ones((bsz, n_ch), device=device, dtype=clean_eeg.dtype)

            if is_jepa and float(torch.rand(1, generator=gen).item()) < float(tcfg["aug_prob"]):
                drop_r = float(mcfg["jepa_mask_ratio_min"] + (mcfg["jepa_mask_ratio_max"] - mcfg["jepa_mask_ratio_min"]) * torch.rand(1, generator=gen).item())
                if float(torch.rand(1, generator=gen).item()) < 0.50:
                    inp_eeg, ch_mask = apply_spatial_block_dropout(clean_eeg, drop_ratio=drop_r, generator=gen)
                else:
                    inp_eeg, ch_mask = apply_channel_dropout(clean_eeg, drop_ratio=drop_r, generator=gen)
                inp_eeg = apply_temporal_jitter(inp_eeg, max_shift_samples=int(tcfg["max_jitter_samples"]), generator=gen)
                snr_lo, snr_hi = float(tcfg["snr_db_range"][0]), float(tcfg["snr_db_range"][1])
                snr_val = snr_lo + (snr_hi - snr_lo) * float(torch.rand(1, generator=gen).item())
                inp_eeg = apply_sleep_artifacts(inp_eeg, snr_db=snr_val, sfreq_hz=sfreq, generator=gen)
            else:
                inp_eeg = clean_eeg

            if is_jepa:
                out = model(inp_eeg, channel_mask=ch_mask, clean_eeg=clean_eeg)
                l_scale = model.logit_scale
            else:
                out = model(inp_eeg, channel_mask=ch_mask)
                l_scale = logit_scale_fixed

            loss = symmetric_infonce_loss(out["z_img"], z_img_gt, l_scale) + float(mcfg["mse_align_weight"]) * F.mse_loss(out["z_img"], z_img_gt)
            if is_jepa:
                loss = loss + float(mcfg["text_align_weight"]) * symmetric_infonce_loss(out["z_txt"], z_txt_gt, l_scale)
                loss = loss + 0.25 * F.cross_entropy(out["coarse_logits"], cid_gt, label_smoothing=0.05)
                h_p = F.normalize(out["h_pred"], dim=-1)
                h_t = F.normalize(out["h_target"], dim=-1)
                loss = loss + float(mcfg["jepa_loss_weight"]) * (F.smooth_l1_loss(h_p, h_t) + (1.0 - (h_p * h_t).sum(dim=-1).mean()))
                loss = loss + float(mcfg.get("sigreg_loss_weight", 0.05)) * sigreg_loss(out["h_pred"])

                with torch.no_grad():
                    full_m = torch.ones((bsz, n_ch), device=device, dtype=clean_eeg.dtype)
                    h_c = model.context_encoder(clean_eeg, channel_mask=full_m)
                    s_c = compute_eeg_signal_stats(clean_eeg, channel_mask=full_m).to(h_c.dtype)
                    bad_eeg, bad_mask = apply_channel_dropout(clean_eeg, drop_ratio=0.45, generator=gen)
                    bad_eeg = apply_sleep_artifacts(bad_eeg, snr_db=1.0, sfreq_hz=sfreq, generator=gen)
                    h_b = model.context_encoder(bad_eeg, channel_mask=bad_mask)
                    s_b = compute_eeg_signal_stats(bad_eeg, channel_mask=bad_mask).to(h_b.dtype)
                rel_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(model.reliability_head(torch.cat([h_c, s_c], dim=-1)).squeeze(-1), torch.ones(bsz, device=device))
                    + F.binary_cross_entropy_with_logits(model.reliability_head(torch.cat([h_b, s_b], dim=-1)).squeeze(-1), torch.zeros(bsz, device=device))
                )
                loss = loss + 0.30 * rel_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if is_jepa:
                model.update_ema_target()
        scheduler.step()
        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            print(f"    [{model_name}] Epoch {ep+1}/{epochs} done ({time.perf_counter()-t0:.1f}s)")

    model.eval()
    return model, time.perf_counter() - t0


@torch.inference_mode()
def evaluate_unseen_subject(
    model: nn.Module,
    model_name: str,
    target_bundle: Any,
    cfg: dict[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate zero-shot on unseen target subject using unlabeled session z-scoring only."""
    sfreq = float(cfg["data"]["sfreq_hz"])
    gen = torch.Generator(device="cpu").manual_seed(999)
    raw_test = target_bundle.eeg_test.to(device)  # [200, 80, 17, 100]
    # Unlabeled session-level standardization (zero label leakage)
    sess_mean = raw_test.mean(dim=(0, 1, 3), keepdim=True)
    sess_std = raw_test.std(dim=(0, 1, 3), keepdim=True).clamp(min=1e-6)
    eeg_test_norm = (raw_test - sess_mean) / sess_std

    img_test = target_bundle.img_feat_test.to(device)
    coarse_bank = target_bundle.coarse_bank.to(device)
    coarse_true_z = coarse_bank[target_bundle.coarse_id_test.to(device)]
    clean_eeg = eeg_test_norm.mean(dim=1)
    occipital_idx = [i for i, ch in enumerate(target_bundle.ch_names) if ch.upper().startswith("O")]

    rows = []

    def _run(x: torch.Tensor, mask: torch.Tensor | None, cond: str, gated: bool = False, ttje: bool = False) -> None:
        if ttje and isinstance(model, NeuroJEPADream):
            out = model.forward_ttje(x, channel_mask=mask, shifts=(-5, 0, 5))
        else:
            out = model(x, channel_mask=mask)
        z = out["z_img"]
        if gated and isinstance(model, NeuroJEPADream):
            fused = model.fuse_with_coarse_text(
                z, out["reliability"], coarse_true_z, z_eeg_txt=z,
                base_text_weight=0.30, conflict_threshold=0.05,
                coarse_logits=out.get("coarse_logits"), coarse_ids=target_bundle.coarse_id_test.to(device),
            )
            z = fused.z_fused
        elif gated:
            z = F.normalize(0.70 * z + 0.30 * coarse_true_z, dim=-1)
        m = retrieval_metrics(z, img_test)
        rows.append({"model": model_name, "target_subject": target_bundle.subject, "condition": cond, **m})

    _run(clean_eeg, None, "clean_eeg_only")
    _run(clean_eeg, None, "clean_multimodal_gated", gated=True)

    d50, m50 = apply_channel_dropout(clean_eeg, drop_ratio=0.50, generator=gen)
    _run(d50, m50, "drop_50pct")
    if occipital_idx:
        docc, mocc = apply_channel_dropout(clean_eeg, drop_ratio=0.25, targeted_indices=occipital_idx)
        _run(docc, mocc, "drop_occipital")

    comb = subsample_and_average_trials(eeg_test_norm, n_reps=5, generator=gen)
    comb, cmask = apply_channel_dropout(comb, drop_ratio=0.25, generator=gen)
    comb = apply_temporal_jitter(comb, max_shift_samples=5, generator=gen)
    comb = apply_sleep_artifacts(comb, snr_db=5.0, sfreq_hz=sfreq, generator=gen)
    _run(comb, cmask, "sleep_stress_eeg_only")
    _run(comb, cmask, "sleep_stress_multimodal_gated", gated=True)
    if isinstance(model, NeuroJEPADream):
        _run(comb, cmask, "sleep_stress_multimodal_ttje", gated=True, ttje=True)

    return rows


def plot_cross_subject(df: pd.DataFrame, out_path: Path) -> None:
    conds = ["clean_eeg_only", "clean_multimodal_gated", "drop_50pct", "drop_occipital", "sleep_stress_eeg_only", "sleep_stress_multimodal_gated"]
    labels = ["Clean EEG", "Clean Multi.", "50% Drop", "Occip. Drop", "Sleep EEG", "Sleep Multi."]
    x = np.arange(len(conds))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, (mkey, mlabel, color) in enumerate([
        ("nice_cnn_cross_subject", "NICE-CNN (Cross-Subject 9->1)", "#2563eb"),
        ("neurojepa_cross_subject", "NeuroJEPA-Dream v4 (Cross-Subject 9->1)", "#dc2626"),
    ]):
        sub = df[df["model"] == mkey].set_index("condition")
        vals = [sub.loc[c, "top5"] * 100 if c in sub.index else 0.0 for c in conds]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w, label=mlabel, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Unseen-Subject 200-Way Top-5 (%)", fontsize=10)
    ax.set_title("Zero-Shot Cross-Subject Transfer (Train: 9 Subjects -> Unseen Target: sub-08)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--target-subject", type=str, default="sub-08")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_subs = [s for s in ALL_SUBJECTS if s != args.target_subject]
    print(f"=== LOSO Cross-Subject Experiment (9 -> {args.target_subject}) on {device} ===")

    eeg_pool, img_pool, txt_pool, cid_pool = load_nine_subject_pool(train_subs, cfg)
    target_bundle = load_things_eeg2(
        subject=args.target_subject,
        eeg_repo_id=cfg["data"]["eeg_repo_id"],
        clip_repo_id=cfg["data"]["clip_repo_id"],
        cache_dir=cfg["output"]["cache_dir"],
    )

    all_rows = []
    for mname in ["nice_cnn_cross_subject", "neurojepa_cross_subject"]:
        model, t_s = train_loso_model(mname, eeg_pool, img_pool, txt_pool, cid_pool, cfg, device, epochs=args.epochs)
        rows = evaluate_unseen_subject(model, mname, target_bundle, cfg, device)
        for r in rows:
            r["train_time_s"] = t_s
        all_rows.extend(rows)
        if mname == "neurojepa_cross_subject":
            ckpt_dir = Path(cfg["output"]["checkpoint_dir"])
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "target_subject": args.target_subject}, ckpt_dir / "neurojepa_cross_subject_best.pt")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    res_dir = Path(cfg["output"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(res_dir / "cross_subject_summary.csv", index=False)
    print("\n=== Cross-Subject Summary ===")
    print(df[["model", "condition", "top1", "top5"]].to_string(index=False))

    fig_dir = Path(cfg["output"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_cross_subject(df, fig_dir / "fig6_cross_subject_transfer.png")
    print("Saved cross-subject figure:", fig_dir / "fig6_cross_subject_transfer.png")


if __name__ == "__main__":
    main()
