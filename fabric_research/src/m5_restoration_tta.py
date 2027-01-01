"""Milestone 5: Fast Physics-Guided Spectral Restoration & Test-Time Adaptation (TTA).

Addresses the severe low-light & motion-blur collapse measured in Milestone 2
(Chenab 97.4% -> 68.5%, AITEX 72.6% -> 8.1%) without slow iterative filtering:
  1. `PhysicsSpectralRestorer`: adaptive luminance/Retinex correction + gentle
     2D-FFT high-frequency deblurring boost (orders of magnitude faster than Yan 2024).
  2. `EntropyPrototypeTTA` (TARD / NC-TTDA 2025-2026 inspired): adapts ONLY
     LayerNorm affine parameters and modality gate weights online on unlabeled
     degraded batches with confidence-filtered entropy minimization + marginal
     diversity regularization (prevents single-class collapse).
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsSpectralRestorer(nn.Module):
    """Adaptive illumination & horizontal-motion-blur restorer in pure PyTorch."""

    def __init__(
        self,
        target_luminance: float = 0.48,
        low_light_trigger: float = 0.38,
        retinex_blend: float = 0.30,
        fft_boost_strength: float = 0.85,
        fft_gain_cap: float = 2.5,
    ) -> None:
        super().__init__()
        self.target_luminance = float(target_luminance)
        self.low_light_trigger = float(low_light_trigger)
        self.retinex_blend = float(retinex_blend)
        self.fft_boost_strength = float(fft_boost_strength)
        self.fft_gain_cap = float(fft_gain_cap)

    @staticmethod
    def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
        k = max(3, int(2 * round(2 * sigma) + 1))
        coords = torch.arange(k, device=x.device, dtype=x.dtype) - (k - 1) / 2.0
        g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1d = g1d / g1d.sum()
        ch = x.shape[1]
        kh = g1d.view(1, 1, 1, k).expand(ch, 1, 1, k).contiguous()
        kv = g1d.view(1, 1, k, 1).expand(ch, 1, k, 1).contiguous()
        pad = k // 2
        y = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kh, groups=ch)
        return F.conv2d(F.pad(y, (0, 0, pad, pad), mode="reflect"), kv, groups=ch)

    def _restore_illumination(self, x: torch.Tensor) -> torch.Tensor:
        lum_w = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        lum = (x * lum_w).sum(dim=1, keepdim=True)
        mean_lum = lum.mean(dim=(-2, -1), keepdim=True).clamp(0.02, 0.98)

        # Trigger only on under-exposed images so clean images remain nearly identical
        dark_mask = (mean_lum < self.low_light_trigger).to(x.dtype)
        if dark_mask.sum().item() == 0:
            return x

        # Adaptive power-law gamma restoring mean luminance toward target_luminance
        gamma_exp = (math.log(self.target_luminance) / torch.log(mean_lum)).clamp(0.28, 1.0)
        x_gamma = torch.pow(x.clamp_min(1e-5), gamma_exp)

        # Gentle multi-scale Retinex normalization for uneven factory shadows
        illum_s = self._gaussian_blur(x.clamp_min(1e-4), sigma=3.0)
        illum_l = self._gaussian_blur(x.clamp_min(1e-4), sigma=9.0)
        illum = (0.5 * illum_s + 0.5 * illum_l).clamp_min(0.02)
        retinex = (x / illum) * mean_lum.clamp_min(0.15)
        retinex = retinex / (retinex.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-4))
        x_ret = 0.5 * retinex + 0.5 * x_gamma

        restored = (1.0 - self.retinex_blend) * x_gamma + self.retinex_blend * x_ret
        return torch.where(dark_mask.bool(), restored.clamp(0.0, 1.0), x)

    def _restore_blur_fft(self, x: torch.Tensor) -> torch.Tensor:
        """Mild directional horizontal high-frequency boost for loom motion blur."""
        bsz, ch, h, w = x.shape
        x_f = x.float()
        fft = torch.fft.fftshift(torch.fft.fft2(x_f), dim=(-2, -1))
        mag = torch.abs(fft)

        # Normalized horizontal frequency coordinate |u_x| in [0, 1]
        fx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=torch.float32).abs().view(1, 1, 1, w)
        fy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32).abs().view(1, 1, h, 1)

        # Measure horizontal vs vertical high-frequency ratio per image
        hf_x = (mag * (fx > 0.35)).sum(dim=(-3, -2, -1))
        hf_y = (mag * (fy > 0.35)).sum(dim=(-3, -2, -1)).clamp_min(1e-6)
        aniso_blur = (hf_x / hf_y)  # drops noticeably under horizontal motion blur

        # Smoothly activate boost only when horizontal sharpness is attenuated (< 0.85)
        need = ((0.85 - aniso_blur) / 0.55).clamp(0.0, 1.0).view(bsz, 1, 1, 1)
        if need.sum().item() < 1e-4:
            return x

        # Soft high-frequency gain curve tapering near Nyquist to avoid noise explosion
        band = fx * torch.exp(-((fx - 0.65) ** 2) / 0.25)
        gain = (1.0 + self.fft_boost_strength * need * band * 2.0).clamp(1.0, self.fft_gain_cap)
        fft_rest = fft * gain
        out = torch.fft.ifft2(torch.fft.ifftshift(fft_rest, dim=(-2, -1))).real
        return out.clamp(0.0, 1.0).to(x.dtype)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self._restore_illumination(x.clamp(0.0, 1.0))
        y = self._restore_blur_fft(y)
        return y.clamp(0.0, 1.0)

    def benchmark_latency_ms(self, sample_batch: torch.Tensor, repeats: int = 5) -> Dict[str, float]:
        # Warm-up
        _ = self.forward(sample_batch)
        if sample_batch.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = self.forward(sample_batch)
        if sample_batch.is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        n_imgs = max(repeats * sample_batch.shape[0], 1)
        ms_per_img = (elapsed * 1000.0) / float(n_imgs)
        return {
            "ms_per_image": float(ms_per_img),
            "fps": float(1000.0 / max(ms_per_img, 1e-6)),
        }


def adapt_and_predict_tta(
    base_adapter: nn.Module,
    prototypes: torch.Tensor,
    v_spatial: torch.Tensor,
    v_freq: torch.Tensor,
    steps: int = 6,
    lr: float = 1.5e-3,
    entropy_margin_frac: float = 0.75,
    lambda_diversity: float = 0.6,
    logit_scale: float = 10.0,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-destructive online Test-Time Adaptation (SAR-style).

    Deep-copies `base_adapter` so original weights are never mutated.
    Adapts ONLY LayerNorm affine params and `gate_net` parameters on unlabeled data.
    """
    dev = torch.device(device)
    adapter = copy.deepcopy(base_adapter).to(dev)
    protos = F.normalize(prototypes.to(dev), p=2, dim=1)

    for p in adapter.parameters():
        p.requires_grad = False

    adapt_params = []
    for name, module in adapter.named_modules():
        if isinstance(module, nn.LayerNorm):
            for p in module.parameters():
                p.requires_grad = True
                adapt_params.append(p)
        if "gate_net" in name:
            for p in module.parameters():
                p.requires_grad = True
                adapt_params.append(p)

    # Deduplicate while preserving order
    unique_params = list({id(p): p for p in adapt_params}.values())
    optimizer = torch.optim.Adam(unique_params, lr=lr)

    vs = v_spatial.to(dev)
    vf = v_freq.to(dev)
    num_classes = protos.shape[0]
    ent_thr = float(entropy_margin_frac) * math.log(max(num_classes, 2))

    adapter.eval()  # disable dropout during TTA
    for _ in range(steps):
        z, _ = adapter(vs, vf)
        logits = (z @ protos.T) * logit_scale
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        ent = -(probs * log_probs).sum(dim=1)  # [B]

        # Confidence filter: avoid noisy high-entropy samples destabilizing adaptation
        reliable = ent < ent_thr
        ent_loss = ent[reliable].mean() if reliable.any() else ent.mean()

        # Marginal class-entropy diversity regularizer (prevents single-class collapse)
        p_mean = probs.mean(dim=0).clamp_min(1e-8)
        div_loss = (p_mean * torch.log(p_mean)).sum()  # equals -H(mean_p)

        loss = ent_loss + lambda_diversity * div_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        z_out, _ = adapter(vs, vf)
        logits_out = (z_out @ protos.T) * logit_scale
        probs_out = F.softmax(logits_out, dim=1)

    return probs_out.cpu(), z_out.cpu()
