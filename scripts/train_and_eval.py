"""Full training, ablation, and sleep/wearable stress-test benchmark for NeuroJEPA-Dream."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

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
from src.dataset import ThingsEEG2Bundle, load_things_eeg2, sample_conflicting_coarse_ids
from src.models import (
    ContrastiveCNNBaseline,
    LinearEEGBaseline,
    NeuroJEPADream,
    compute_eeg_signal_stats,
    sigreg_loss,
    symmetric_infonce_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def retrieval_metrics(pred_z: torch.Tensor, target_bank: torch.Tensor) -> dict[str, float]:
    """Evaluate 200-way zero-shot retrieval Top-1, Top-5, and mean cosine similarity."""
    pred_n = F.normalize(pred_z.float(), dim=-1)
    bank_n = F.normalize(target_bank.float(), dim=-1)
    sim = pred_n @ bank_n.T  # [N, N]
    n = sim.shape[0]
    labels = torch.arange(n, device=sim.device)
    top1 = (sim.argmax(dim=-1) == labels).float().mean().item()
    top5_idx = sim.topk(k=min(5, n), dim=-1).indices
    top5 = (top5_idx == labels.unsqueeze(-1)).any(dim=-1).float().mean().item()
    diag_cos = sim.diag().mean().item()
    return {"top1": top1, "top5": top5, "cos_sim": diag_cos}


def build_model(model_name: str, cfg: dict[str, Any], n_channels: int, n_times: int) -> nn.Module:
    mcfg = cfg["model"]
    embed_dim = int(cfg["data"]["embed_dim"])
    if model_name == "linear_baseline":
        return LinearEEGBaseline(n_channels=n_channels, n_times=n_times, embed_dim=embed_dim)
    if model_name == "nice_cnn_baseline":
        return ContrastiveCNNBaseline(n_channels=n_channels, n_times=n_times, embed_dim=embed_dim)
    if model_name == "jepa_no_mask":
        return NeuroJEPADream(
            n_channels=n_channels,
            n_times=n_times,
            d_model=int(mcfg["d_model"]),
            n_heads=int(mcfg["n_heads"]),
            n_layers=int(mcfg["n_layers"]),
            embed_dim=embed_dim,
            dropout=float(mcfg["dropout"]),
            ema_decay=float(mcfg["ema_decay"]),
            use_jepa_predictor=False,
            use_text_head=False,
        )
    if model_name == "jepa_vision_only":
        return NeuroJEPADream(
            n_channels=n_channels,
            n_times=n_times,
            d_model=int(mcfg["d_model"]),
            n_heads=int(mcfg["n_heads"]),
            n_layers=int(mcfg["n_layers"]),
            embed_dim=embed_dim,
            dropout=float(mcfg["dropout"]),
            ema_decay=float(mcfg["ema_decay"]),
            use_jepa_predictor=True,
            use_text_head=False,
        )
    if model_name == "neurojepa_dream":
        return NeuroJEPADream(
            n_channels=n_channels,
            n_times=n_times,
            d_model=int(mcfg["d_model"]),
            n_heads=int(mcfg["n_heads"]),
            n_layers=int(mcfg["n_layers"]),
            embed_dim=embed_dim,
            dropout=float(mcfg["dropout"]),
            ema_decay=float(mcfg["ema_decay"]),
            use_jepa_predictor=True,
            use_text_head=True,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def train_single_model(
    model_name: str,
    bundle: ThingsEEG2Bundle,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, float]]:
    set_seed(seed)
    n_train, n_reps, n_ch, n_t = bundle.eeg_train.shape
    model = build_model(model_name, cfg, n_channels=n_ch, n_times=n_t).to(device)

    # Split training concepts (1654 concepts * 10 images) cleanly without concept leakage
    val_frac = float(cfg["training"]["val_fraction"])
    n_concepts = n_train // 10 if n_train % 10 == 0 else n_train
    perm_c = torch.randperm(n_concepts, generator=torch.Generator().manual_seed(seed))
    n_val_c = max(1, int(round(n_concepts * val_frac)))
    val_c = set(perm_c[:n_val_c].tolist())

    if n_train % 10 == 0:
        train_idx = [i for i in range(n_train) if (i // 10) not in val_c]
        val_idx = [i for i in range(n_train) if (i // 10) in val_c]
    else:
        train_idx = [i for i in range(n_train) if i not in val_c]
        val_idx = [i for i in range(n_train) if i in val_c]

    # Average repetitions for clean target EEG while also keeping single-trial variance during augmentation
    eeg_clean_all = bundle.eeg_train.mean(dim=1)  # [N_train, C, T]
    # Per-channel standardization fitted strictly on train_idx
    tr_subset = eeg_clean_all[train_idx]
    ch_mean = tr_subset.mean(dim=(0, 2), keepdim=True)
    ch_std = tr_subset.std(dim=(0, 2), keepdim=True).clamp(min=1e-6)

    eeg_tr_norm = (bundle.eeg_train[train_idx] - ch_mean.unsqueeze(1)) / ch_std.unsqueeze(1)
    eeg_val_norm = (eeg_clean_all[val_idx] - ch_mean) / ch_std

    ds_train = TensorDataset(
        eeg_tr_norm,
        bundle.img_feat_train[train_idx],
        bundle.txt_feat_train[train_idx],
        bundle.coarse_id_train[train_idx],
    )
    loader = DataLoader(
        ds_train,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    logit_scale_fixed = torch.tensor(np.log(1.0 / float(cfg["model"]["temperature"])), device=device)
    is_jepa = isinstance(model, NeuroJEPADream) and model.use_jepa_predictor
    use_text = isinstance(model, NeuroJEPADream) and model.use_text_head

    mcfg = cfg["model"]
    tcfg = cfg["training"]
    sfreq = float(cfg["data"]["sfreq_hz"])
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)

    best_val_top5 = -1.0
    best_state: dict[str, Any] | None = None
    t0 = time.perf_counter()

    val_eeg_dev = eeg_val_norm.to(device)
    val_img_dev = bundle.img_feat_train[val_idx].to(device)

    for _epoch in range(epochs):
        model.train()
        for eeg_reps, z_img_gt, z_txt_gt, cid_gt in loader:
            eeg_reps = eeg_reps.to(device)       # [B, R, C, T]
            z_img_gt = z_img_gt.to(device)       # [B, 1024]
            z_txt_gt = z_txt_gt.to(device)       # [B, 1024]
            cid_gt = cid_gt.to(device, dtype=torch.long)  # [B]
            bsz = eeg_reps.shape[0]

            clean_eeg = eeg_reps.mean(dim=1)     # [B, C, T]
            ch_mask = torch.ones((bsz, n_ch), device=device, dtype=clean_eeg.dtype)

            if is_jepa:
                # Sample random repetition subset (1..R) to build low-SNR invariance
                r_pick = int(torch.randint(1, n_reps + 1, (1,), generator=gen).item())
                if r_pick < n_reps:
                    perm_r = torch.randperm(n_reps, generator=gen)[:r_pick].to(device)
                    inp_eeg = eeg_reps[:, perm_r].mean(dim=1)
                else:
                    inp_eeg = clean_eeg.clone()

                # Apply sleep/wearable corruptions with probability aug_prob
                if float(torch.rand(1, generator=gen).item()) < float(tcfg["aug_prob"]):
                    drop_r = float(
                        mcfg["jepa_mask_ratio_min"]
                        + (mcfg["jepa_mask_ratio_max"] - mcfg["jepa_mask_ratio_min"])
                        * torch.rand(1, generator=gen).item()
                    )
                    # Mix EEG-JEPA/STST-JEPA contiguous spatial block masking (50%) with scattered dropout (50%)
                    if float(torch.rand(1, generator=gen).item()) < 0.50:
                        inp_eeg, ch_mask = apply_spatial_block_dropout(inp_eeg, drop_ratio=drop_r, generator=gen)
                    else:
                        inp_eeg, ch_mask = apply_channel_dropout(inp_eeg, drop_ratio=drop_r, generator=gen)
                    inp_eeg = apply_temporal_jitter(
                        inp_eeg, max_shift_samples=int(tcfg["max_jitter_samples"]), generator=gen
                    )
                    snr_lo, snr_hi = float(tcfg["snr_db_range"][0]), float(tcfg["snr_db_range"][1])
                    snr_val = snr_lo + (snr_hi - snr_lo) * float(torch.rand(1, generator=gen).item())
                    inp_eeg = apply_sleep_artifacts(inp_eeg, snr_db=snr_val, sfreq_hz=sfreq, generator=gen)
            else:
                inp_eeg = clean_eeg

            if isinstance(model, NeuroJEPADream):
                out = model(inp_eeg, channel_mask=ch_mask, clean_eeg=clean_eeg if is_jepa else None)
                l_scale = model.logit_scale
            else:
                out = model(inp_eeg, channel_mask=ch_mask)
                l_scale = logit_scale_fixed

            loss_img = symmetric_infonce_loss(out["z_img"], z_img_gt, l_scale)
            loss_mse = F.mse_loss(out["z_img"], z_img_gt)
            loss = loss_img + float(mcfg["mse_align_weight"]) * loss_mse

            if use_text:
                loss_txt = symmetric_infonce_loss(out["z_txt"], z_txt_gt, l_scale)
                loss = loss + float(mcfg["text_align_weight"]) * loss_txt
            if isinstance(model, NeuroJEPADream) and "coarse_logits" in out:
                loss_coarse = F.cross_entropy(out["coarse_logits"], cid_gt, label_smoothing=0.05)
                loss = loss + 0.25 * loss_coarse

            if is_jepa and "h_target" in out:
                h_pred_n = F.normalize(out["h_pred"], dim=-1)
                h_tgt_n = F.normalize(out["h_target"], dim=-1)
                loss_jepa = F.smooth_l1_loss(h_pred_n, h_tgt_n) + (1.0 - (h_pred_n * h_tgt_n).sum(dim=-1).mean())
                loss = loss + float(mcfg["jepa_loss_weight"]) * loss_jepa
                # LeJEPA / Laya (2026) SIGReg isotropic Gaussian regularization on full NeuroJEPA-Dream
                if model_name == "neurojepa_dream" and float(mcfg.get("sigreg_loss_weight", 0.0)) > 0.0:
                    loss = loss + float(mcfg["sigreg_loss_weight"]) * sigreg_loss(out["h_pred"])

            # Train reliability head on diverse single-mode & combined corruptions so it catches
            # noise-only (0 dB REM/EMG), electrode-loss-only (50-65% drop), and combined degradation.
            if isinstance(model, NeuroJEPADream):
                with torch.no_grad():
                    full_m = torch.ones((bsz, n_ch), device=device, dtype=clean_eeg.dtype)
                    h_clean_det = model.context_encoder(clean_eeg, channel_mask=full_m)
                    stats_clean = compute_eeg_signal_stats(clean_eeg, channel_mask=full_m).to(h_clean_det.dtype)

                    mode = int(torch.randint(0, 3, (1,), generator=gen).item())
                    if mode == 0:
                        # Severe REM/EMG artifact with all electrodes connected
                        bad_eeg = apply_sleep_artifacts(clean_eeg, snr_db=0.0, sfreq_hz=sfreq, generator=gen)
                        bad_mask = full_m
                    elif mode == 1:
                        # Severe electrode detachment alone
                        bad_eeg, bad_mask = apply_channel_dropout(clean_eeg, drop_ratio=0.55, generator=gen)
                    else:
                        # Combined electrode detachment + strong sleep artifact
                        bad_eeg, bad_mask = apply_channel_dropout(clean_eeg, drop_ratio=0.40, generator=gen)
                        bad_eeg = apply_sleep_artifacts(bad_eeg, snr_db=2.0, sfreq_hz=sfreq, generator=gen)

                    h_bad_det = model.context_encoder(bad_eeg, channel_mask=bad_mask)
                    stats_bad = compute_eeg_signal_stats(bad_eeg, channel_mask=bad_mask).to(h_bad_det.dtype)
                logit_clean = model.reliability_head(torch.cat([h_clean_det, stats_clean], dim=-1)).squeeze(-1)
                logit_bad = model.reliability_head(torch.cat([h_bad_det, stats_bad], dim=-1)).squeeze(-1)
                rel_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(logit_clean, torch.ones(bsz, device=device))
                    + F.binary_cross_entropy_with_logits(logit_bad, torch.zeros(bsz, device=device))
                )
                loss = loss + 0.30 * rel_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if is_jepa:
                model.update_ema_target()

        scheduler.step()

        # Quick validation check on unseen validation concepts
        model.eval()
        with torch.no_grad():
            val_out = model(val_eeg_dev)
            val_m = retrieval_metrics(val_out["z_img"], val_img_dev)
            if val_m["top5"] > best_val_top5:
                best_val_top5 = val_m["top5"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    # Attach normalization stats cleanly for deployment / demo
    model.register_buffer("ch_mean", ch_mean.to(device))
    model.register_buffer("ch_std", ch_std.to(device))

    # Calibrate conflict threshold strictly on the validation split (zero test leakage)
    if isinstance(model, NeuroJEPADream):
        with torch.no_grad():
            val_out_final = model(val_eeg_dev)
            val_probe = F.normalize(val_out_final["z_img"], dim=-1)
            c_bank_dev = bundle.coarse_bank.to(device)
            val_true_ids = bundle.coarse_id_train[val_idx].to(device, dtype=torch.long)
            val_conf_ids = sample_conflicting_coarse_ids(
                bundle.coarse_id_train[val_idx], len(bundle.coarse_names), generator=torch.Generator().manual_seed(seed + 555)
            ).to(device, dtype=torch.long)
            cos_t = (val_probe * c_bank_dev[val_true_ids]).sum(dim=-1)
            cos_f = (val_probe * c_bank_dev[val_conf_ids]).sum(dim=-1)
            val_probs = F.softmax(val_out_final["coarse_logits"], dim=-1)
            p_t = val_probs.gather(1, val_true_ids.unsqueeze(1)).squeeze(1)
            p_f = val_probs.gather(1, val_conf_ids.unsqueeze(1)).squeeze(1)
            cons_t = 0.55 * cos_t + 0.45 * p_t
            cons_f = 0.55 * cos_f + 0.45 * p_f
            # Midpoint between mean true-recall consistency and mean conflicting-recall consistency
            cal_thr = float(0.5 * (cons_t.mean().item() + cons_f.mean().item()))
            model.register_buffer("calibrated_conflict_thr", torch.tensor(cal_thr, device=device))

    n_params = sum(p.numel() for p in model.parameters())
    return model, {
        "train_time_s": float(train_time_s),
        "best_val_top5": float(best_val_top5),
        "num_params": int(n_params),
    }


@torch.inference_mode()
def evaluate_all_conditions(
    model: nn.Module,
    model_name: str,
    bundle: ThingsEEG2Bundle,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run clean, unimodal, multimodal, sleep-corruption, conflict, and resource evaluations."""
    model.eval()
    ch_mean = model.ch_mean.to(device)
    ch_std = model.ch_std.to(device)
    sfreq = float(cfg["data"]["sfreq_hz"])
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)

    eeg_test_norm = (bundle.eeg_test.to(device) - ch_mean.unsqueeze(1)) / ch_std.unsqueeze(1)  # [200, 80, C, T]
    img_test = bundle.img_feat_test.to(device)
    txt_test = bundle.txt_feat_test.to(device)
    coarse_bank = bundle.coarse_bank.to(device)
    coarse_true_z = coarse_bank[bundle.coarse_id_test.to(device)]
    conflict_ids = sample_conflicting_coarse_ids(bundle.coarse_id_test, len(bundle.coarse_names), generator=gen)
    coarse_conflict_z = coarse_bank[conflict_ids.to(device)]

    rows: list[dict[str, Any]] = []

    def eval_tensor(
        eeg_in: torch.Tensor,
        ch_mask: torch.Tensor | None,
        cond_group: str,
        cond_name: str,
        use_coarse: str = "none",
        use_ttje: bool = False,
    ) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
        if use_ttje and isinstance(model, NeuroJEPADream):
            out = model.forward_ttje(eeg_in, channel_mask=ch_mask, shifts=(-5, 0, 5))
        else:
            out = model(eeg_in, channel_mask=ch_mask)
        z_eeg = out["z_img"]
        z_eeg_txt = out["z_txt"]
        rel = out["reliability"]
        c_logits = out.get("coarse_logits", None)

        if use_coarse == "none":
            z_final = z_eeg
        elif use_coarse == "true_naive":
            z_final = F.normalize(0.70 * z_eeg + 0.30 * coarse_true_z, dim=-1)
        elif use_coarse == "conflict_naive":
            z_final = F.normalize(0.70 * z_eeg + 0.30 * coarse_conflict_z, dim=-1)
        elif use_coarse == "true_gated" and isinstance(model, NeuroJEPADream):
            fused = model.fuse_with_coarse_text(
                z_eeg, rel, coarse_true_z, z_eeg_txt=z_eeg, base_text_weight=0.30,
                coarse_logits=c_logits, coarse_ids=bundle.coarse_id_test.to(device),
            )
            z_final = fused.z_fused
        elif use_coarse == "conflict_gated" and isinstance(model, NeuroJEPADream):
            fused = model.fuse_with_coarse_text(
                z_eeg, rel, coarse_conflict_z, z_eeg_txt=z_eeg, base_text_weight=0.30,
                coarse_logits=c_logits, coarse_ids=conflict_ids.to(device),
            )
            z_final = fused.z_fused
        else:
            z_final = z_eeg

        m = retrieval_metrics(z_final, img_test)
        rows.append(
            {
                "subject": bundle.subject,
                "model": model_name,
                "seed": seed,
                "group": cond_group,
                "condition": cond_name,
                "top1": m["top1"],
                "top5": m["top5"],
                "cos_sim": m["cos_sim"],
                "mean_reliability": float(rel.mean().item()),
            }
        )
        return m, {"z_final": z_final, "z_eeg": z_eeg, "z_txt": z_eeg_txt, "reliability": rel, "coarse_logits": c_logits}

    # 1. Clean 80-rep EEG-only & Multimodal (True Recall vs Conflicting Recall)
    clean_eeg = eeg_test_norm.mean(dim=1)
    _, clean_out = eval_tensor(clean_eeg, None, "clean", "eeg_only")
    eval_tensor(clean_eeg, None, "multimodal", "eeg_plus_coarse_naive", use_coarse="true_naive")
    eval_tensor(clean_eeg, None, "conflict", "eeg_plus_conflict_naive", use_coarse="conflict_naive")
    if isinstance(model, NeuroJEPADream):
        eval_tensor(clean_eeg, None, "multimodal", "eeg_plus_coarse_gated", use_coarse="true_gated")
        eval_tensor(clean_eeg, None, "conflict", "eeg_plus_conflict_gated", use_coarse="conflict_gated")

    # 2. Missing Electrodes (random 25%, 50% + targeted occipital 25%)
    occipital_idx = [i for i, ch in enumerate(bundle.ch_names) if ch.upper().startswith("O")]
    for r in cfg["evaluation"]["missing_channel_ratios"]:
        if r == 0.0:
            continue
        c_eeg, c_mask = apply_channel_dropout(clean_eeg, drop_ratio=float(r), generator=gen)
        eval_tensor(c_eeg, c_mask, "missing_electrodes", f"drop_{int(r*100)}pct")
    if occipital_idx:
        occ_eeg, occ_mask = apply_channel_dropout(
            clean_eeg, drop_ratio=0.25, targeted_indices=occipital_idx
        )
        eval_tensor(occ_eeg, occ_mask, "missing_electrodes", "drop_occipital")

    # 3. Low-SNR Trial Repetitions (80 -> 20 -> 5 -> 1 single-trial)
    for n_r in cfg["evaluation"]["trial_repetitions"]:
        if n_r == eeg_test_norm.shape[1]:
            continue
        sub_eeg = subsample_and_average_trials(eeg_test_norm, n_reps=int(n_r), generator=gen)
        eval_tensor(sub_eeg, None, "trial_snr", f"reps_{n_r}")

    # 4. Temporal Onset Jitter (+/- 50 ms, +/- 100 ms) + v4 TTJE
    for j_ms in cfg["evaluation"]["jitter_ms_levels"]:
        if j_ms == 0:
            continue
        shift_samp = max(1, int(round((j_ms / 1000.0) * sfreq)))
        j_eeg = apply_temporal_jitter(clean_eeg, max_shift_samples=shift_samp, generator=gen)
        eval_tensor(j_eeg, None, "temporal_jitter", f"jitter_{j_ms}ms")
        if model_name == "neurojepa_dream":
            eval_tensor(j_eeg, None, "temporal_jitter_ttje", f"jitter_{j_ms}ms_ttje", use_ttje=True)

    # 5. Physiological Sleep Artifacts (REM EOG + EMG noise at 10, 5, 0 dB)
    noisy_0db_rel = None
    for snr in cfg["evaluation"]["noise_snr_db_levels"]:
        if snr is None:
            continue
        n_eeg = apply_sleep_artifacts(clean_eeg, snr_db=float(snr), sfreq_hz=sfreq, generator=gen)
        _, n_out = eval_tensor(n_eeg, None, "sleep_artifacts", f"snr_{int(snr)}dB")
        if snr == 0.0:
            noisy_0db_rel = n_out["reliability"]

    # 6. Combined Realistic Sleep Stress Test (5 reps + 25% missing + 50ms jitter + 5 dB artifacts)
    comb_eeg = subsample_and_average_trials(eeg_test_norm, n_reps=5, generator=gen)
    comb_eeg, comb_mask = apply_channel_dropout(comb_eeg, drop_ratio=0.25, generator=gen)
    comb_eeg = apply_temporal_jitter(comb_eeg, max_shift_samples=5, generator=gen)
    comb_eeg = apply_sleep_artifacts(comb_eeg, snr_db=5.0, sfreq_hz=sfreq, generator=gen)
    _, comb_out = eval_tensor(comb_eeg, comb_mask, "combined_sleep", "sleep_stress_eeg_only")
    if isinstance(model, NeuroJEPADream):
        eval_tensor(comb_eeg, comb_mask, "combined_sleep", "sleep_stress_multimodal_gated", use_coarse="true_gated")
        if model_name == "neurojepa_dream":
            eval_tensor(comb_eeg, comb_mask, "combined_sleep_ttje", "sleep_stress_eeg_only_ttje", use_ttje=True)
            eval_tensor(comb_eeg, comb_mask, "combined_sleep_ttje", "sleep_stress_multimodal_gated_ttje", use_coarse="true_gated", use_ttje=True)

    # 7. Diagnostics: Conflict Detection AUROC (v4 hybrid cosine + 20-way coarse prob), Corruption Detection AUROC
    z_eeg_clean = clean_out["z_eeg"]
    z_probe_clean = F.normalize(z_eeg_clean, dim=-1)
    cos_t_np = (z_probe_clean * coarse_true_z).sum(dim=-1).cpu().numpy()
    cos_f_np = (z_probe_clean * coarse_conflict_z).sum(dim=-1).cpu().numpy()
    if clean_out.get("coarse_logits") is not None and isinstance(model, NeuroJEPADream):
        probs_clean = F.softmax(clean_out["coarse_logits"], dim=-1)
        p_t_np = probs_clean.gather(1, bundle.coarse_id_test.to(device, dtype=torch.long).unsqueeze(1)).squeeze(1).cpu().numpy()
        p_f_np = probs_clean.gather(1, conflict_ids.to(device, dtype=torch.long).unsqueeze(1)).squeeze(1).cpu().numpy()
        cons_true = 0.55 * cos_t_np + 0.45 * p_t_np
        cons_conf = 0.55 * cos_f_np + 0.45 * p_f_np
    else:
        cons_true = cos_t_np
        cons_conf = cos_f_np
    y_conf = np.concatenate([np.zeros_like(cons_true), np.ones_like(cons_conf)])
    # Higher score = more likely conflict = -consistency
    conflict_scores = np.concatenate([-cons_true, -cons_conf])
    conflict_auroc = float(roc_auc_score(y_conf, conflict_scores))
    cal_buf = getattr(model, "calibrated_conflict_thr", None)
    thr_pred = -float(cal_buf.item()) if cal_buf is not None else float(np.median(conflict_scores))
    conflict_f1 = float(f1_score(y_conf, (conflict_scores >= thr_pred).astype(int)))

    corruption_auroc = 0.5
    if noisy_0db_rel is not None and isinstance(model, NeuroJEPADream):
        rel_clean = clean_out["reliability"].cpu().numpy()
        rel_bad = noisy_0db_rel.cpu().numpy()
        y_corr = np.concatenate([np.zeros_like(rel_clean), np.ones_like(rel_bad)])
        corr_scores = np.concatenate([1.0 - rel_clean, 1.0 - rel_bad])
        corruption_auroc = float(roc_auc_score(y_corr, corr_scores))

    # Measure single-sample inference latency & peak VRAM
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    sample_one = clean_eeg[:1]
    for _ in range(10):
        _ = model(sample_one)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_lat0 = time.perf_counter()
    n_bench = 100
    for _ in range(n_bench):
        _ = model(sample_one)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = ((time.perf_counter() - t_lat0) / n_bench) * 1000.0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    diagnostics = {
        "conflict_auroc": conflict_auroc,
        "conflict_f1": conflict_f1,
        "corruption_auroc": corruption_auroc,
        "latency_ms_per_sample": float(latency_ms),
        "peak_vram_mb": peak_vram_mb,
        "clean_sim_matrix": (z_eeg_clean @ img_test.T).cpu(),
        "sleep_sim_matrix": (comb_out["z_eeg"] @ img_test.T).cpu(),
    }
    return rows, diagnostics


def extract_failure_examples(
    baseline_sim: torch.Tensor,
    jepa_sim: torch.Tensor,
    test_concepts: list[str],
    coarse_names: list[str],
    coarse_ids: torch.Tensor,
    max_cases: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    favorable, unfavorable = [], []
    n = len(test_concepts)
    for i in range(n):
        b_top5 = baseline_sim[i].topk(5).indices.tolist()
        j_top5 = jepa_sim[i].topk(5).indices.tolist()
        b_hit = i in b_top5
        j_hit = i in j_top5
        entry = {
            "test_idx": i,
            "ground_truth": test_concepts[i],
            "coarse_category": coarse_names[int(coarse_ids[i])],
            "baseline_top5": [test_concepts[k] for k in b_top5],
            "neurojepa_top5": [test_concepts[k] for k in j_top5],
        }
        if (not b_hit) and j_hit and len(favorable) < max_cases:
            favorable.append(entry)
        elif (not j_hit) and len(unfavorable) < max_cases:
            unfavorable.append(entry)
    return {"favorable_jepa_fixes_baseline": favorable, "unfavorable_remaining_failures": unfavorable}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate NeuroJEPA-Dream on THINGS-EEG2.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-open-clip", action="store_true", help="Use train-only KMeans coarse bank without OpenCLIP download")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    subjects = args.subjects or [cfg["data"]["primary_subject"]]
    seeds = args.seeds or [int(s) for s in cfg["training"]["seeds"]]

    results_dir = Path(cfg["output"]["results_dir"])
    ckpt_dir = Path(cfg["output"]["checkpoints_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running NeuroJEPA-Dream on {device} | subjects={subjects} | seeds={seeds}")

    models_to_run = [
        "linear_baseline",
        "nice_cnn_baseline",
        "jepa_no_mask",
        "jepa_vision_only",
        "neurojepa_dream",
    ]

    all_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    saved_sims: dict[str, torch.Tensor] = {}
    primary_meta: dict[str, Any] | None = None

    for sub in subjects:
        print(f"\n=== Loading THINGS-EEG2 subject: {sub} ===")
        bundle = load_things_eeg2(
            subject=sub,
            eeg_repo_id=cfg["data"]["eeg_repo_id"],
            clip_repo_id=cfg["data"]["clip_repo_id"],
            cache_dir=cfg["output"]["cache_dir"],
            use_open_clip_coarse=not args.no_open_clip,
        )
        if primary_meta is None:
            primary_meta = {
                "test_concepts": list(bundle.test_concepts),
                "coarse_names": list(bundle.coarse_names),
                "coarse_id_test": bundle.coarse_id_test.clone(),
            }

        # Evaluate Unimodal Coarse-Text-Only baseline (deterministic)
        coarse_z = bundle.coarse_bank[bundle.coarse_id_test]
        txt_only_m = retrieval_metrics(coarse_z, bundle.img_feat_test)
        all_rows.append(
            {
                "subject": sub,
                "model": "coarse_text_only",
                "seed": seeds[0],
                "group": "clean",
                "condition": "text_only",
                "top1": txt_only_m["top1"],
                "top5": txt_only_m["top5"],
                "cos_sim": txt_only_m["cos_sim"],
                "mean_reliability": 1.0,
            }
        )
        print(f"  [Unimodal Coarse-Text-Only] Top-1={txt_only_m['top1']*100:.2f}%, Top-5={txt_only_m['top5']*100:.2f}%")

        for m_name in models_to_run:
            for seed in seeds:
                model, train_info = train_single_model(m_name, bundle, cfg, seed=seed, device=device)
                cond_rows, diag = evaluate_all_conditions(model, m_name, bundle, cfg, seed=seed, device=device)
                all_rows.extend(cond_rows)

                resource_rows.append(
                    {
                        "subject": sub,
                        "model": m_name,
                        "seed": seed,
                        "num_params": train_info["num_params"],
                        "train_time_s": train_info["train_time_s"],
                        "latency_ms_per_sample": diag["latency_ms_per_sample"],
                        "peak_vram_mb": diag["peak_vram_mb"],
                        "conflict_auroc": diag["conflict_auroc"],
                        "conflict_f1": diag["conflict_f1"],
                        "corruption_auroc": diag["corruption_auroc"],
                    }
                )

                clean_r = [r for r in cond_rows if r["condition"] == "eeg_only"][0]
                sleep_r = [r for r in cond_rows if r["condition"] == "sleep_stress_eeg_only"][0]
                print(
                    f"  [{sub} | {m_name:18s} | s={seed}] "
                    f"Clean Top1={clean_r['top1']*100:5.2f}% Top5={clean_r['top5']*100:5.2f}% | "
                    f"SleepStress Top1={sleep_r['top1']*100:5.2f}% Top5={sleep_r['top5']*100:5.2f}% | "
                    f"ConfAUROC={diag['conflict_auroc']:.3f} CorrAUROC={diag['corruption_auroc']:.3f}"
                )

                # Save primary subject seed-0 checkpoint for live Gradio demo
                if sub == subjects[0] and seed == seeds[0]:
                    if m_name in ("nice_cnn_baseline", "neurojepa_dream"):
                        saved_sims[m_name] = diag["sleep_sim_matrix"]
                        torch.save(
                            {
                                "model_name": m_name,
                                "subject": sub,
                                "seed": seed,
                                "state_dict": model.state_dict(),
                                "config": cfg,
                                "ch_names": bundle.ch_names,
                            },
                            ckpt_dir / f"{m_name}_{sub}_best.pt",
                        )

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Free subject EEG arrays immediately and save incremental progress
        pd.DataFrame(all_rows).to_csv(results_dir / "all_runs.csv", index=False)
        del bundle
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_all = pd.DataFrame(all_rows)
    df_res = pd.DataFrame(resource_rows)

    summary = (
        df_all.groupby(["group", "condition", "model"], as_index=False)
        .agg(
            top1_mean=("top1", "mean"),
            top1_std=("top1", "std"),
            top5_mean=("top5", "mean"),
            top5_std=("top5", "std"),
            cos_sim_mean=("cos_sim", "mean"),
            reliability_mean=("mean_reliability", "mean"),
            n_runs=("top1", "count"),
        )
        .fillna(0.0)
    )

    res_summary = (
        df_res.groupby(["model"], as_index=False)
        .agg(
            num_params=("num_params", "first"),
            train_time_s_mean=("train_time_s", "mean"),
            latency_ms_mean=("latency_ms_per_sample", "mean"),
            peak_vram_mb_max=("peak_vram_mb", "max"),
            conflict_auroc_mean=("conflict_auroc", "mean"),
            conflict_auroc_std=("conflict_auroc", "std"),
            conflict_f1_mean=("conflict_f1", "mean"),
            corruption_auroc_mean=("corruption_auroc", "mean"),
            corruption_auroc_std=("corruption_auroc", "std"),
        )
        .fillna(0.0)
    )

    df_all.to_csv(results_dir / "all_runs.csv", index=False)
    summary.to_csv(results_dir / "summary_table.csv", index=False)
    res_summary.to_csv(results_dir / "resource_and_diagnostics.csv", index=False)

    failure_cases = {}
    if primary_meta is not None and "nice_cnn_baseline" in saved_sims and "neurojepa_dream" in saved_sims:
        failure_cases = extract_failure_examples(
            baseline_sim=saved_sims["nice_cnn_baseline"],
            jepa_sim=saved_sims["neurojepa_dream"],
            test_concepts=primary_meta["test_concepts"],
            coarse_names=primary_meta["coarse_names"],
            coarse_ids=primary_meta["coarse_id_test"],
        )
        with (results_dir / "failure_cases.json").open("w", encoding="utf-8") as f:
            json.dump(failure_cases, f, indent=2)

    with (results_dir / "raw_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": cfg,
                "environment": {
                    "device": str(device),
                    "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                    "torch_version": torch.__version__,
                },
                "summary": summary.to_dict(orient="records"),
                "resources": res_summary.to_dict(orient="records"),
            },
            f,
            indent=2,
        )

    print(f"\nCompleted! Saved results to {results_dir.resolve()} and checkpoints to {ckpt_dir.resolve()}")


if __name__ == "__main__":
    main()
