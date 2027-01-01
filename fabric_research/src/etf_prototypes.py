"""Simplex ETF hyperspherical prototypes & class-frequency-adaptive temperature loss.

Addresses severe class imbalance in industrial fabric inspection (e.g., Stain > 50%
vs. Selvet / Gray Stitch < 10%) where fixed-temperature contrastive training allows
majority classes to dominate angular gradients.
"""

from __future__ import annotations

from typing import Sequence

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_simplex_etf(num_classes: int, feat_dim: int, seed: int = 42) -> torch.Tensor:
    """Generate exact Simplex Equiangular Tight Frame (ETF) prototypes.

    Returns a tensor P of shape [num_classes, feat_dim] satisfying:
        - ||p_c||_2 = 1 for all c
        - p_i^T p_j = -1 / (num_classes - 1) for all i != j
        - sum_c p_c = 0
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if feat_dim < num_classes - 1:
        raise ValueError(
            f"feat_dim ({feat_dim}) must be >= num_classes - 1 ({num_classes - 1}) for Simplex ETF"
        )

    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if num_classes == 2:
        u = torch.randn(feat_dim, generator=gen, dtype=torch.float64)
        u = u / u.norm().clamp_min(1e-12)
        return torch.stack([u, -u], dim=0).float()

    # Centering projector H = I_C - (1/C) 1 1^T has rank C - 1
    # Construct orthonormal basis of its range in R^C, then embed via orthonormal U in R^{d x (C-1)}
    eye_c = torch.eye(num_classes, dtype=torch.float64)
    ones = torch.ones(num_classes, num_classes, dtype=torch.float64) / float(num_classes)
    centering = eye_c - ones

    # Eigendecomposition of centering gives exact orthonormal frame in R^C
    eigvals, eigvecs = torch.linalg.eigh(centering)
    subspace_c = eigvecs[:, 1:]  # [C, C-1] corresponding to eigenvalue 1.0

    # Random orthonormal embedding R^{C-1} -> R^{feat_dim}
    raw = torch.randn(feat_dim, num_classes - 1, generator=gen, dtype=torch.float64)
    q_mat, _ = torch.linalg.qr(raw, mode="reduced")  # [feat_dim, C-1]

    # P_t = sqrt(C / (C-1)) * Q * subspace_c^T  -> shape [feat_dim, C]
    scale = math.sqrt(float(num_classes) / float(num_classes - 1))
    proto = scale * (q_mat @ subspace_c.T)  # [feat_dim, C]
    proto = proto.T.contiguous()  # [C, feat_dim]
    proto = F.normalize(proto, p=2, dim=1)
    return proto.float()


def compute_class_temperatures(
    class_counts: Sequence[int] | torch.Tensor,
    tau0: float = 0.1,
    alpha: float = 0.25,
    tau_min: float = 0.04,
    tau_max: float = 0.25,
) -> torch.Tensor:
    """Compute class-frequency-adaptive temperatures.

    tau_c = clip(tau0 * (n_c / N_max) ** alpha, tau_min, tau_max)
    Minority classes (smaller n_c) receive lower tau_c, amplifying their angular gradients.
    """
    counts = torch.as_tensor(class_counts, dtype=torch.float32)
    if counts.ndim != 1 or counts.numel() == 0:
        raise ValueError("class_counts must be a non-empty 1D sequence")
    if (counts <= 0).any():
        raise ValueError("All class counts must be strictly positive")

    n_max = counts.max().clamp_min(1.0)
    taus = float(tau0) * torch.pow(counts / n_max, float(alpha))
    return torch.clamp(taus, min=float(tau_min), max=float(tau_max))


class AdaptiveTempETFLoss(nn.Module):
    """Adaptive-Temperature Cosine Margin Loss against fixed Simplex ETF prototypes."""

    def __init__(
        self,
        class_counts: Sequence[int],
        tau0: float = 0.1,
        alpha: float = 0.25,
        margin: float = 0.10,
        lambda_align: float = 0.25,
        tau_min: float = 0.04,
        tau_max: float = 0.25,
        use_adaptive_temp: bool = True,
        use_margin: bool = True,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.tau0 = float(tau0)
        self.alpha = float(alpha)
        self.margin = float(margin)
        self.lambda_align = float(lambda_align)
        self.use_adaptive_temp = bool(use_adaptive_temp)
        self.use_margin = bool(use_margin)
        self.label_smoothing = float(label_smoothing)

        if self.use_adaptive_temp:
            temps = compute_class_temperatures(class_counts, tau0, alpha, tau_min, tau_max)
        else:
            temps = torch.full((len(class_counts),), float(tau0), dtype=torch.float32)
        self.register_buffer("class_temps", temps)

    def forward(
        self,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        z = F.normalize(embeddings, p=2, dim=1)
        p = F.normalize(prototypes, p=2, dim=1)

        cos_sim = z @ p.T  # [B, C]
        logits_base = cos_sim
        if self.use_margin and self.margin > 0.0:
            margin_mask = torch.zeros_like(cos_sim)
            margin_mask.scatter_(1, targets.unsqueeze(1), self.margin)
            logits_base = cos_sim - margin_mask

        # Scale each class logit column by its adaptive inverse temperature 1 / tau_c
        temps = self.class_temps.to(device=z.device, dtype=z.dtype).unsqueeze(0)
        logits = logits_base / temps

        ce_loss = F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)
        if self.lambda_align > 0.0:
            target_cos = cos_sim.gather(1, targets.unsqueeze(1)).squeeze(1)
            align_loss = (1.0 - target_cos).mean()
        else:
            align_loss = z.new_tensor(0.0)

        return ce_loss + self.lambda_align * align_loss
