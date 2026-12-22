"""Models for NeuroJEPA-Dream: Baselines and Multimodal Masked-Electrode JEPA Architecture.

Includes:
  1. LinearEEGBaseline: Simple reference linear projection (EEG -> CLIP 1024-d).
  2. ContrastiveCNNBaseline: NICE-EEG inspired spatiotemporal ConvNet trained with InfoNCE.
  3. NeuroJEPADream: Channel-aware spatiotemporal Transformer with:
       - JEPA EMA target encoder + latent predictor for masked/corrupted EEG recovery
       - Dual-target (CLIP-Image + CLIP-Text) cross-modal alignment
       - Signal reliability & abstention head
       - Conflict-aware multimodal fusion gate (EEG + Coarse Semantic Text)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearEEGBaseline(nn.Module):
    """Simple linear reference baseline mapping flattened EEG [B, C, T] -> [B, embed_dim]."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, embed_dim: int = 1024, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(n_channels * n_times),
            nn.Dropout(dropout),
            nn.Linear(n_channels * n_times, embed_dim),
        )

    def forward(
        self, eeg: torch.Tensor, channel_mask: Optional[torch.Tensor] = None
    ) -> dict[str, torch.Tensor]:
        z = F.normalize(self.net(eeg), dim=-1)
        return {"z_img": z, "z_txt": z, "reliability": torch.ones(eeg.shape[0], device=eeg.device)}


class ContrastiveCNNBaseline(nn.Module):
    """NICE-EEG inspired spatiotemporal CNN baseline trained with contrastive InfoNCE."""

    def __init__(self, n_channels: int = 17, n_times: int = 100, embed_dim: int = 1024, dropout: float = 0.3) -> None:
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, kernel_size=(1, 15), stride=(1, 1), padding=(0, 7)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, kernel_size=(n_channels, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 5), stride=(1, 5)),
            nn.Dropout(dropout),
        )
        feat_dim = 40 * (n_times // 5)
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, embed_dim),
        )

    def forward(
        self, eeg: torch.Tensor, channel_mask: Optional[torch.Tensor] = None
    ) -> dict[str, torch.Tensor]:
        x = eeg.unsqueeze(1)  # [B, 1, C, T]
        h = self.tsconv(x)
        z = F.normalize(self.projector(h), dim=-1)
        return {"z_img": z, "z_txt": z, "reliability": torch.ones(eeg.shape[0], device=eeg.device)}


class MultiScaleTemporalStem(nn.Module):
    """Preserves exact ERP temporal structure (P100/N170/P300) per EEG channel: [B, C, T] -> [B, C, d_model]."""

    def __init__(self, n_times: int = 100, d_model: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=5, stride=5, padding=0),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        t_out = max(1, ((n_times + 1) // 2) // 5)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * t_out, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        bsz, n_ch, n_t = eeg.shape
        x = eeg.reshape(bsz * n_ch, 1, n_t)
        h = self.conv(x)
        tokens = self.proj(h)
        return tokens.view(bsz, n_ch, -1)


class ChannelTransformerEncoder(nn.Module):
    """Channel-aware Transformer encoder preserving spatiotemporal ERP topography across EEG electrodes."""

    def __init__(
        self,
        n_channels: int = 17,
        n_times: int = 100,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.stem = MultiScaleTemporalStem(n_times=n_times, d_model=d_model, dropout=dropout)
        self.channel_pos = nn.Parameter(torch.randn(1, n_channels, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        # Spatially-preserving channel readout (retains electrode identity instead of collapsing to 1 mean vector)
        self.spatial_readout = nn.Sequential(
            nn.Linear(n_channels * 32, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.ch_compress = nn.Linear(d_model, 32)
        # STST-JEPA inspired shallow spatiotemporal residual path preserving crisp P100/N170/P300 timing
        self.shallow_skip = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(n_channels * n_times),
            nn.Dropout(dropout),
            nn.Linear(n_channels * n_times, d_model),
            nn.LayerNorm(d_model),
        )
        self.shallow_gate = nn.Parameter(torch.tensor(0.35))

    def forward(self, eeg: torch.Tensor, channel_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, n_ch, _ = eeg.shape
        tokens = self.stem(eeg)  # [B, C, D]
        if channel_mask is not None:
            m = channel_mask.unsqueeze(-1).to(dtype=tokens.dtype)
            mask_tok = self.mask_token.expand(bsz, n_ch, -1)
            tokens = tokens * m + mask_tok * (1.0 - m)
            active_frac = channel_mask.to(dtype=tokens.dtype).mean(dim=-1, keepdim=True)
            masked_eeg = eeg * m
        else:
            active_frac = torch.ones((bsz, 1), dtype=tokens.dtype, device=tokens.device)
            masked_eeg = eeg
        tokens = tokens + self.channel_pos[:, :n_ch, :]
        encoded = self.out_norm(self.transformer(tokens))  # [B, C, D]
        # Combine global summary + spatially ordered readout + active-fraction-gated shallow ERP shortcut
        mean_pool = encoded.mean(dim=1)
        spatial_flat = self.ch_compress(encoded).reshape(bsz, n_ch * 32)
        shallow_feat = self.shallow_skip(masked_eeg) * (active_frac * torch.sigmoid(self.shallow_gate))
        return mean_pool + self.spatial_readout(spatial_flat) + shallow_feat


def compute_eeg_signal_stats(eeg: torch.Tensor, channel_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute lightweight per-trial physiological quality indicators [B, 4].

    Features:
      1. Active channel fraction (1.0 = all electrodes connected)
      2. Log RMS amplitude of active channels
      3. High-frequency / total power ratio (captures EMG bursts)
      4. Low-frequency / total power ratio (captures EOG / REM drift)
    """
    bsz, n_ch, n_t = eeg.shape
    device = eeg.device
    if channel_mask is None:
        active_frac = torch.ones((bsz, 1), device=device, dtype=torch.float32)
    else:
        active_frac = channel_mask.float().mean(dim=-1, keepdim=True)

    x = eeg.float()
    rms = torch.sqrt(x.pow(2).mean(dim=(1, 2), keepdim=False).clamp(min=1e-8)).unsqueeze(-1)
    log_rms = torch.log1p(rms)

    # Simple FFT band ratios (assuming ~100 Hz sampling rate: 0..50 Hz)
    spec = torch.fft.rfft(x, dim=-1).abs().pow(2).mean(dim=1)  # [B, F]
    total_pow = spec.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    n_f = spec.shape[-1]
    low_end = max(2, int(n_f * 0.08))    # ~0 - 4 Hz (EOG/delta drift)
    high_start = max(low_end + 1, int(n_f * 0.60))  # ~30 - 50 Hz (EMG/high-freq)
    low_ratio = spec[:, :low_end].sum(dim=-1, keepdim=True) / total_pow
    high_ratio = spec[:, high_start:].sum(dim=-1, keepdim=True) / total_pow

    return torch.cat([active_frac, log_rms, high_ratio, low_ratio], dim=-1)


@dataclass
class FusionOutput:
    z_fused: torch.Tensor
    z_eeg: torch.Tensor
    reliability: torch.Tensor
    consistency: torch.Tensor
    is_conflict: torch.Tensor
    should_abstain: torch.Tensor
    text_weight: torch.Tensor


class NeuroJEPADream(nn.Module):
    """Multimodal Masked-Electrode JEPA model with Reliability & Conflict-Aware Fusion."""

    def __init__(
        self,
        n_channels: int = 17,
        n_times: int = 100,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        embed_dim: int = 1024,
        dropout: float = 0.25,
        ema_decay: float = 0.996,
        use_jepa_predictor: bool = True,
        use_text_head: bool = True,
        num_coarse_classes: int = 20,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.d_model = d_model
        self.embed_dim = embed_dim
        self.ema_decay = ema_decay
        self.use_jepa_predictor = use_jepa_predictor
        self.use_text_head = use_text_head

        # Context encoder (receives masked / corrupted EEG)
        self.context_encoder = ChannelTransformerEncoder(
            n_channels=n_channels, n_times=n_times, d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout
        )

        # JEPA EMA Target Encoder (receives clean, unmasked EEG during training; stop-grad)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # JEPA Latent Predictor: maps context latent + channel mask -> predicted clean neural latent
        self.jepa_predictor = nn.Sequential(
            nn.Linear(d_model + n_channels, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        # Cross-modal visual alignment head (OpenCLIP ViT-H/14 image space)
        self.proj_img = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, embed_dim),
        )

        # Cross-modal semantic text alignment head (OpenCLIP ViT-H/14 text space)
        self.proj_txt = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, embed_dim),
        )

        # Learned signal reliability head predicting per-trial trustworthiness in (0, 1)
        self.reliability_head = nn.Sequential(
            nn.Linear(d_model + 4, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # v4: Direct 20-way coarse semantic classifier for sharper neural-verbal conflict detection
        self.coarse_head = nn.Linear(d_model, num_coarse_classes)

        # Learnable logit scale (CLIP-style temperature)
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / 0.07).log())

    @torch.no_grad()
    def update_ema_target(self) -> None:
        m = self.ema_decay
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(m).add_(p_ctx.data, alpha=1.0 - m)

    def forward(
        self,
        eeg: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
        clean_eeg: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_ch, _ = eeg.shape
        device = eeg.device
        if channel_mask is None:
            channel_mask = torch.ones((bsz, n_ch), dtype=eeg.dtype, device=device)

        h_ctx = self.context_encoder(eeg, channel_mask=channel_mask)

        if self.use_jepa_predictor:
            h_pred = h_ctx + self.jepa_predictor(torch.cat([h_ctx, channel_mask.to(h_ctx.dtype)], dim=-1))
        else:
            h_pred = h_ctx

        z_img = F.normalize(self.proj_img(h_pred), dim=-1)
        z_txt = F.normalize(self.proj_txt(h_pred), dim=-1) if self.use_text_head else z_img
        coarse_logits = self.coarse_head(h_pred)

        stats = compute_eeg_signal_stats(eeg, channel_mask=channel_mask).to(h_pred.dtype)
        rel_logit = self.reliability_head(torch.cat([h_pred.detach(), stats], dim=-1)).squeeze(-1)
        reliability = torch.sigmoid(rel_logit)

        out = {
            "h_ctx": h_ctx,
            "h_pred": h_pred,
            "z_img": z_img,
            "z_txt": z_txt,
            "coarse_logits": coarse_logits,
            "rel_logit": rel_logit,
            "reliability": reliability,
            "signal_stats": stats,
        }

        if clean_eeg is not None and self.use_jepa_predictor:
            with torch.no_grad():
                full_mask = torch.ones((bsz, n_ch), dtype=clean_eeg.dtype, device=device)
                h_target = self.target_encoder(clean_eeg, channel_mask=full_mask)
            out["h_target"] = h_target

        return out

    @torch.no_grad()
    def forward_ttje(
        self,
        eeg: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
        shifts: tuple[int, ...] = (-5, 0, 5),
    ) -> dict[str, torch.Tensor]:
        """v4 Test-Time Jitter Ensembling (TTJE): reliability-weighted multi-shift inference.

        Evaluates the EEG window at shifted temporal offsets (e.g. -50ms, 0ms, +50ms at 100 Hz)
        to recover visual ERP alignment under unaligned dream/wearable temporal onset jitter.
        """
        z_imgs, z_txts, c_logits, rels = [], [], [], []
        for s in shifts:
            if s == 0:
                x_s = eeg
            else:
                x_s = torch.roll(eeg, shifts=s, dims=-1)
            o = self.forward(x_s, channel_mask=channel_mask)
            z_imgs.append(o["z_img"])
            z_txts.append(o["z_txt"])
            c_logits.append(o["coarse_logits"])
            rels.append(o["reliability"])

        rel_stack = torch.stack(rels, dim=0)  # [S, B]
        weights = F.softmax(rel_stack * 2.0, dim=0).unsqueeze(-1)  # [S, B, 1]
        z_img_ens = F.normalize((torch.stack(z_imgs, dim=0) * weights).sum(dim=0), dim=-1)
        z_txt_ens = F.normalize((torch.stack(z_txts, dim=0) * weights).sum(dim=0), dim=-1)
        c_logits_ens = (torch.stack(c_logits, dim=0) * weights).sum(dim=0)
        rel_ens = rel_stack.max(dim=0).values

        return {
            "z_img": z_img_ens,
            "z_txt": z_txt_ens,
            "coarse_logits": c_logits_ens,
            "reliability": rel_ens,
        }

    @torch.no_grad()
    def fuse_with_coarse_text(
        self,
        z_eeg: torch.Tensor,
        reliability: torch.Tensor,
        z_coarse_text: Optional[torch.Tensor] = None,
        z_eeg_txt: Optional[torch.Tensor] = None,
        base_text_weight: float = 0.30,
        conflict_threshold: Optional[float] = None,
        abstain_threshold: float = 0.35,
        coarse_logits: Optional[torch.Tensor] = None,
        coarse_ids: Optional[torch.Tensor] = None,
    ) -> FusionOutput:
        """Conflict-aware, reliability-gated multimodal fusion of EEG and optional coarse text.

        Computes cross-modal consistency in the shared CLIP text space (z_eeg_txt vs z_coarse_text)
        to avoid image-text modality gap bias, using a validation-calibrated conflict threshold.
        """
        bsz = z_eeg.shape[0]
        device = z_eeg.device
        z_eeg_n = F.normalize(z_eeg, dim=-1)

        should_abstain = reliability < abstain_threshold

        if z_coarse_text is None:
            return FusionOutput(
                z_fused=z_eeg_n,
                z_eeg=z_eeg_n,
                reliability=reliability,
                consistency=torch.ones(bsz, device=device),
                is_conflict=torch.zeros(bsz, dtype=torch.bool, device=device),
                should_abstain=should_abstain,
                text_weight=torch.zeros(bsz, device=device),
            )

        z_txt_n = F.normalize(z_coarse_text.to(device=device, dtype=z_eeg_n.dtype), dim=-1)
        z_probe = F.normalize(z_eeg_txt.to(device=device, dtype=z_eeg_n.dtype), dim=-1) if z_eeg_txt is not None else z_eeg_n
        cos_consistency = (z_probe * z_txt_n).sum(dim=-1)  # [-1, 1]
        if coarse_logits is not None and coarse_ids is not None:
            probs = F.softmax(coarse_logits.to(device=device, dtype=z_eeg_n.dtype), dim=-1)
            p_cid = probs.gather(1, coarse_ids.to(device=device, dtype=torch.long).unsqueeze(1)).squeeze(1)
            consistency = 0.55 * cos_consistency + 0.45 * p_cid
        else:
            consistency = cos_consistency

        if conflict_threshold is None:
            buf = getattr(self, "calibrated_conflict_thr", None)
            thr = float(buf.item()) if buf is not None else 0.08
        else:
            thr = float(conflict_threshold)

        # Conflict occurs when EEG is reasonably reliable yet disagrees with verbal recall
        is_conflict = (consistency < thr) & (~should_abstain)

        # Gate text weight: zero out conflicting text; otherwise blend adaptively with reliability
        w_txt = torch.where(
            is_conflict,
            torch.zeros_like(consistency),
            torch.clamp(base_text_weight * (1.20 - 0.35 * reliability), min=0.15, max=0.40),
        )
        z_fused = F.normalize((1.0 - w_txt.unsqueeze(-1)) * z_eeg_n + w_txt.unsqueeze(-1) * z_txt_n, dim=-1)

        return FusionOutput(
            z_fused=z_fused,
            z_eeg=z_eeg_n,
            reliability=reliability,
            consistency=consistency,
            is_conflict=is_conflict,
            should_abstain=should_abstain,
            text_weight=w_txt,
        )


def symmetric_infonce_loss(z_a: torch.Tensor, z_b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric CLIP-style InfoNCE loss between normalized embeddings z_a and z_b."""
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * (z_a @ z_b.T)
    labels = torch.arange(z_a.shape[0], device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 128,
    num_knots: int = 17,
    lam: float = 1.0,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (SIGReg) from LeJEPA (arXiv:2511.08544) & Laya (2026).

    Projects batch embeddings Z [N, D] onto random unit directions on S^{D-1} and minimizes
    the Epps-Pulley L2 distance between their Empirical Characteristic Function (ECF) and
    the standard normal CF exp(-t^2 / 2), preventing dimensional shrinkage/collapse.
    """
    z_f = z.float()
    # Standardize per-feature lightly so scale matches N(0, 1) target without collapsing gradient
    z_centered = z_f - z_f.mean(dim=0, keepdim=True)
    bsz, dim = z_centered.shape
    if bsz < 4:
        return torch.tensor(0.0, device=z.device, dtype=z.dtype)

    u = F.normalize(torch.randn(num_slices, dim, device=z.device), p=2, dim=-1)  # [M, D]
    proj = u @ z_centered.T  # [M, N]

    t_knots = torch.linspace(0.2, 4.0, num_knots, device=z.device)
    dt = t_knots[1] - t_knots[0]
    weights = torch.full_like(t_knots, dt)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    weights = weights * torch.exp(-(t_knots ** 2) / (2.0 * (lam ** 2)))

    theta = proj.unsqueeze(-1) * t_knots.view(1, 1, -1)  # [M, N, K]
    ecf_cos = torch.cos(theta).mean(dim=1)               # [M, K]
    ecf_sin = torch.sin(theta).mean(dim=1)               # [M, K]
    target_cf = torch.exp(-0.5 * (t_knots ** 2)).view(1, -1)

    diff_sq = (ecf_cos - target_cf) ** 2 + (ecf_sin ** 2)
    ep_stat = torch.sum(diff_sq * weights.view(1, -1), dim=-1)
    return ep_stat.mean().to(dtype=z.dtype)
