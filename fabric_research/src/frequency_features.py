"""Parameter-free 2D-FFT radial-azimuthal spectral feature extractor.

Designed for periodic textile weave/pitch disruptions (e.g., Weave Error,
Pitch Difference, Gray Stitch, Selvet) where purely spatial ViT encoders
miss subtle harmonic distortions.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class RadialSpectralExtractor(nn.Module):
    """Extracts a fixed-length illumination-invariant 2D-FFT spectral descriptor.

    Output vector layout (default out_dim = 16 + 8 + 4 = 28):
        - [0 : num_radial_bins]: radial log-magnitude energy profile
        - [num_radial_bins : num_radial_bins + num_angle_bins]: azimuthal energy profile
        - [-4:]: [high_freq_ratio, mid_freq_ratio, spectral_entropy, anisotropy_index]
    """

    def __init__(
        self,
        num_radial_bins: int = 16,
        num_angle_bins: int = 8,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.num_radial_bins = int(num_radial_bins)
        self.num_angle_bins = int(num_angle_bins)
        self.eps = float(eps)
        self.out_dim = self.num_radial_bins + self.num_angle_bins + 4
        self._cache: dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, ...]] = {}

    def _get_geometry(
        self, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (height, width, str(device), dtype)
        if key in self._cache:
            return self._cache[key]

        # 2D separable Hann window to prevent border spectral leakage
        wy = torch.hann_window(height, periodic=False, device=device, dtype=dtype)
        wx = torch.hann_window(width, periodic=False, device=device, dtype=dtype)
        window = wy[:, None] * wx[None, :]

        # Centered normalized polar coordinates
        cy, cx = height // 2, width // 2
        yy = torch.arange(height, device=device, dtype=dtype) - cy
        xx = torch.arange(width, device=device, dtype=dtype) - cx
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        radius = torch.sqrt(gx * gx + gy * gy)
        r_max = radius.max().clamp_min(self.eps)
        r_norm = radius / r_max

        # Fold angles into [0, pi) exploiting Hermitian symmetry of real-image FFT
        angle = torch.atan2(gy, gx) % torch.pi

        radial_bin = torch.clamp(
            (r_norm * self.num_radial_bins).long(), 0, self.num_radial_bins - 1
        ).reshape(-1)
        angle_bin = torch.clamp(
            (angle / torch.pi * self.num_angle_bins).long(), 0, self.num_angle_bins - 1
        ).reshape(-1)

        radial_counts = torch.bincount(radial_bin, minlength=self.num_radial_bins).to(dtype).clamp_min(1.0)
        angle_counts = torch.bincount(angle_bin, minlength=self.num_angle_bins).to(dtype).clamp_min(1.0)

        high_mask = (r_norm > 0.5).to(dtype)
        mid_mask = ((r_norm >= 0.2) & (r_norm <= 0.5)).to(dtype)

        bundle = (window, radial_bin, angle_bin, radial_counts, angle_counts, torch.stack([high_mask, mid_mask]))
        self._cache[key] = bundle
        return bundle

    def forward(
        self, x: torch.Tensor, return_spectrum: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Compute spectral descriptors for a batch of images [B, C, H, W]."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor [B, C, H, W], got shape {tuple(x.shape)}")

        bsz, channels, height, width = x.shape
        device, dtype = x.device, x.dtype

        if channels == 3:
            weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            gray = (x * weights).sum(dim=1)
        else:
            gray = x.mean(dim=1)

        # Remove DC illumination offset per image
        gray = gray - gray.mean(dim=(-2, -1), keepdim=True)
        window, radial_bin, angle_bin, radial_counts, angle_counts, masks = self._get_geometry(
            height, width, device, dtype
        )
        high_mask, mid_mask = masks[0], masks[1]

        # Compute centered log-magnitude spectrum in float32 for numerical stability
        spec_in = (gray * window).float()
        fft_shifted = torch.fft.fftshift(torch.fft.fft2(spec_in), dim=(-2, -1))
        log_mag = torch.log1p(torch.abs(fft_shifted)).to(dtype)

        flat_mag = log_mag.reshape(bsz, -1)

        radial_sum = flat_mag.new_zeros(bsz, self.num_radial_bins)
        radial_sum.scatter_add_(1, radial_bin.unsqueeze(0).expand(bsz, -1), flat_mag)
        radial_prof = radial_sum / radial_counts.unsqueeze(0)

        angle_sum = flat_mag.new_zeros(bsz, self.num_angle_bins)
        angle_sum.scatter_add_(1, angle_bin.unsqueeze(0).expand(bsz, -1), flat_mag)
        angle_prof = angle_sum / angle_counts.unsqueeze(0)

        # Normalize radial & azimuthal profiles for illumination-scale invariance
        radial_norm = radial_prof / (radial_prof.mean(dim=1, keepdim=True) + self.eps)
        angle_norm = angle_prof / (angle_prof.mean(dim=1, keepdim=True) + self.eps)

        # Summary scalar statistics
        total_energy = log_mag.sum(dim=(-2, -1)).clamp_min(self.eps)
        high_ratio = (log_mag * high_mask).sum(dim=(-2, -1)) / total_energy
        mid_ratio = (log_mag * mid_mask).sum(dim=(-2, -1)) / total_energy

        probs = flat_mag / (flat_mag.sum(dim=1, keepdim=True) + self.eps)
        max_entropy = torch.log(flat_mag.new_tensor(float(height * width))).clamp_min(self.eps)
        entropy = -(probs * torch.log(probs + self.eps)).sum(dim=1) / max_entropy

        anisotropy = (angle_prof.max(dim=1).values - angle_prof.min(dim=1).values) / (
            angle_prof.mean(dim=1) + self.eps
        )

        scalars = torch.stack([high_ratio, mid_ratio, entropy, anisotropy], dim=1)
        descriptor = torch.cat([radial_norm, angle_norm, scalars], dim=1)

        if return_spectrum:
            return descriptor, log_mag
        return descriptor
