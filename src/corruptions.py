"""Physiologically inspired sleep/wearable EEG corruption & domain-shift simulators.

Implements controlled, quantitative perturbations for THINGS-EEG2 evaluation:
  1. Missing / detached electrodes (random or occipital-targeted channel dropout)
  2. REM eye-movement (EOG low-frequency drift/saccades) + muscle (EMG high-frequency bursts) artifacts
  3. Temporal onset jitter (simulating unknown stimulus onset in dreams / mental imagery)
  4. Low-SNR trial sub-averaging (80 -> 20 -> 5 -> 1 single-trial repetition)
"""

from __future__ import annotations

from typing import Optional

import torch


def apply_channel_dropout(
    eeg: torch.Tensor,
    drop_ratio: float,
    generator: Optional[torch.Generator] = None,
    targeted_indices: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero out a fraction of EEG channels and return (corrupted_eeg, channel_mask).

    Args:
        eeg: [B, C, T] tensor.
        drop_ratio: Fraction of channels in [0.0, 1.0) to drop.
        generator: Optional RNG for reproducibility.
        targeted_indices: If provided, drop these exact channel indices first.

    Returns:
        corrupted_eeg: [B, C, T] with dropped channels zeroed.
        channel_mask: [B, C] float tensor (1.0 = active, 0.0 = missing/detached).
    """
    bsz, n_ch, _ = eeg.shape
    device = eeg.device
    mask = torch.ones((bsz, n_ch), dtype=eeg.dtype, device=device)

    if drop_ratio <= 0.0:
        return eeg.clone(), mask

    n_drop = max(1, min(n_ch - 1, int(round(n_ch * drop_ratio))))
    if targeted_indices is not None:
        drop_cols = targeted_indices[:n_drop]
        mask[:, drop_cols] = 0.0
    else:
        for b in range(bsz):
            perm = torch.randperm(n_ch, generator=generator, device="cpu")[:n_drop].to(device)
            mask[b, perm] = 0.0

    corrupted = eeg * mask.unsqueeze(-1)
    return corrupted, mask


def apply_spatial_block_dropout(
    eeg: torch.Tensor,
    drop_ratio: float,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop a contiguous block of adjacent EEG electrodes (EEG-JEPA / STST-JEPA style).

    Simulates realistic sleep/wearable headband detachment when a user rests on one side,
    preventing trivial interpolation from immediate neighboring electrodes.
    """
    bsz, n_ch, _ = eeg.shape
    device = eeg.device
    mask = torch.ones((bsz, n_ch), dtype=eeg.dtype, device=device)

    if drop_ratio <= 0.0:
        return eeg.clone(), mask

    n_drop = max(1, min(n_ch - 1, int(round(n_ch * drop_ratio))))
    for b in range(bsz):
        start = int(torch.randint(0, n_ch, (1,), generator=generator, device="cpu").item())
        block = [(start + k) % n_ch for k in range(n_drop)]
        mask[b, block] = 0.0

    return eeg * mask.unsqueeze(-1), mask


def apply_temporal_jitter(
    eeg: torch.Tensor,
    max_shift_samples: int,
    generator: Optional[torch.Generator] = None,
    fixed_shift: Optional[int] = None,
) -> torch.Tensor:
    """Shift EEG time series left/right to simulate unaligned dream/imagery onset.

    Uses zero-padding at boundaries (avoiding circular wrap-around leakage).
    """
    if max_shift_samples <= 0 and not fixed_shift:
        return eeg.clone()

    bsz, n_ch, n_t = eeg.shape
    out = torch.zeros_like(eeg)
    for b in range(bsz):
        if fixed_shift is not None:
            shift = int(fixed_shift)
        else:
            shift = int(
                torch.randint(
                    -max_shift_samples, max_shift_samples + 1, (1,), generator=generator, device="cpu"
                ).item()
            )
        if shift == 0:
            out[b] = eeg[b]
        elif shift > 0:
            if shift < n_t:
                out[b, :, shift:] = eeg[b, :, : n_t - shift]
        else:
            s = -shift
            if s < n_t:
                out[b, :, : n_t - s] = eeg[b, :, s:]
    return out


def apply_sleep_artifacts(
    eeg: torch.Tensor,
    snr_db: Optional[float],
    sfreq_hz: float = 100.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Inject realistic physiological sleep/wearable artifacts scaled to target SNR (dB).

    Combines:
      - Low-frequency EOG / REM ocular drift (0.5 - 3.0 Hz sinusoidal/ramp waves)
      - High-frequency EMG muscle bursts (broadband Gaussian bursts localized in time)
    """
    if snr_db is None:
        return eeg.clone()

    bsz, n_ch, n_t = eeg.shape
    device = eeg.device
    dtype = eeg.dtype
    t = torch.linspace(0.0, n_t / sfreq_hz, steps=n_t, device=device, dtype=torch.float32)

    # 1. Low-frequency EOG/REM ocular drift (0.5 - 3.0 Hz)
    freqs = 0.5 + 2.5 * torch.rand((bsz, n_ch, 1), generator=generator, device="cpu").to(device)
    phases = 2.0 * torch.pi * torch.rand((bsz, n_ch, 1), generator=generator, device="cpu").to(device)
    eog_wave = torch.sin(2.0 * torch.pi * freqs * t.view(1, 1, -1) + phases)

    # 2. Broadband EMG / sensor thermal noise with localized burst envelope
    emg_raw = torch.randn((bsz, n_ch, n_t), generator=generator, device="cpu").to(device)
    burst_center = torch.rand((bsz, 1, 1), generator=generator, device="cpu").to(device) * (n_t / sfreq_hz)
    burst_env = 0.4 + 0.6 * torch.exp(-0.5 * ((t.view(1, 1, -1) - burst_center) / 0.12) ** 2)
    emg_burst = emg_raw * burst_env

    noise = 0.6 * eog_wave + 0.4 * emg_burst

    # Scale noise per sample to achieve exact target SNR in dB
    sig_power = eeg.float().pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    noise_power = noise.pow(2).mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * torch.sqrt(target_noise_power / noise_power)

    return (eeg.float() + scaled_noise).to(dtype=dtype)


def subsample_and_average_trials(
    eeg_trials: torch.Tensor,
    n_reps: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Average `n_reps` randomly sampled repetitions from [N_concepts, R_total, C, T]."""
    n_items, r_total, _, _ = eeg_trials.shape
    k = max(1, min(r_total, int(n_reps)))
    if k == r_total:
        return eeg_trials.mean(dim=1)
    out = []
    for i in range(n_items):
        idx = torch.randperm(r_total, generator=generator, device="cpu")[:k].to(eeg_trials.device)
        out.append(eeg_trials[i, idx].mean(dim=0))
    return torch.stack(out, dim=0)
