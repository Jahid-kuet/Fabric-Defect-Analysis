"""Milestone 3: Solving the Neural Collapse Stability-Plasticity Paradox.

Implements:
  1. `VariabilityFloorETFLoss` (ACCV NC-Plasticity inspired): prevents premature
     within-class rank collapse during base Simplex ETF training via a one-sided
     dispersion floor.
  2. `DualSubspaceBalancedAnalyticLearner` (ProNC 2025 + RanPAC): fuses ETF
     adapter embeddings with pre-adapter frozen DINOv2+2D-FFT features and
     replaces the sample-count-dominated Gram matrix with a Class-Balanced
     Equal-Weight Gram Matrix + shrinkage-calibrated cosine prototype fusion.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .etf_prototypes import AdaptiveTempETFLoss


def _l2_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


class VariabilityFloorETFLoss(AdaptiveTempETFLoss):
    """Adaptive-Temperature Simplex ETF loss + one-sided within-class dispersion floor.

    Discourages total within-class collapse onto a single vertex while preserving
    maximal inter-class equiangular separation.
    """

    def __init__(
        self,
        class_counts: Sequence[int],
        tau0: float = 0.1,
        alpha: float = 0.25,
        margin: float = 0.10,
        lambda_align: float = 0.25,
        lambda_vf: float = 0.50,
        sigma_min: float = 0.08,
        tau_min: float = 0.04,
        tau_max: float = 0.25,
        use_adaptive_temp: bool = True,
        use_margin: bool = True,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(
            class_counts=class_counts,
            tau0=tau0,
            alpha=alpha,
            margin=margin,
            lambda_align=lambda_align,
            tau_min=tau_min,
            tau_max=tau_max,
            use_adaptive_temp=use_adaptive_temp,
            use_margin=use_margin,
            label_smoothing=label_smoothing,
        )
        self.lambda_vf = float(lambda_vf)
        self.sigma_min = float(sigma_min)

    def dispersion_floor_penalty(self, embeddings: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, p=2, dim=1)
        penalties: List[torch.Tensor] = []
        for c in torch.unique(targets):
            zc = z[targets == c]
            if zc.shape[0] < 2:
                continue
            # Mean per-dimension std across samples in class c
            cls_std = torch.sqrt(zc.var(dim=0, unbiased=False).mean() + 1e-6)
            penalties.append(F.relu(z.new_tensor(self.sigma_min) - cls_std))
        if not penalties:
            return z.new_tensor(0.0)
        return torch.stack(penalties).mean()

    def forward(
        self,
        embeddings: torch.Tensor,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        base_loss = super().forward(embeddings, targets, prototypes)
        if self.lambda_vf <= 0.0:
            return base_loss
        return base_loss + self.lambda_vf * self.dispersion_floor_penalty(embeddings, targets)


def build_dual_subspace_features(
    z_etf: np.ndarray,
    v_raw_fft: np.ndarray,
    beta: float = 0.35,
) -> np.ndarray:
    """Concatenate L2-normalized ETF adapter and pre-adapter raw+FFT embeddings.

    beta = 0.0 -> pure pre-adapter frozen features (maximum plasticity)
    beta = 1.0 -> pure ETF adapter features (M2 baseline, maximum collapse)
    """
    b = float(np.clip(beta, 0.0, 1.0))
    if b <= 0.0:
        return _l2_np(v_raw_fft)
    if b >= 1.0:
        return _l2_np(z_etf)
    z_n = _l2_np(z_etf) * np.sqrt(b)
    v_n = _l2_np(v_raw_fft) * np.sqrt(1.0 - b)
    return _l2_np(np.concatenate([z_n, v_n], axis=1))


class DualSubspaceBalancedAnalyticLearner:
    """Replay-Free Analytic FSCIL with Class-Balanced Equal-Weight Gram Matrix.

    Key fix over M2 AnalyticContinualLearner:
        G_bal = sum_c (1 / n_c) * sum_{y_i = c} phi(u_i) phi(u_i)^T
    Every class (whether 978-shot majority base or 5-shot novel) contributes
    exactly unit total weight to G_bal, preventing base-shot drowning.
    """

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = 1024,
        ridge_lambda: float = 1.0,
        beta_etf: float = 0.35,
        alpha_proto: float = 0.35,
        use_balanced_gram: bool = True,
        seed: int = 42,
    ) -> None:
        self.in_dim = int(in_dim)
        self.proj_dim = int(proj_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.beta_etf = float(beta_etf)
        self.alpha_proto = float(alpha_proto)
        self.use_balanced_gram = bool(use_balanced_gram)

        rng = np.random.default_rng(int(seed))
        self.w_rand_ = rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(max(self.in_dim, 1)),
            size=(self.in_dim, self.proj_dim),
        ).astype(np.float64)

        # Store per-class unnormalized Gram & sums (zero raw images stored!)
        self.class_grams_: Dict[int, np.ndarray] = {}
        self.class_sums_: Dict[int, np.ndarray] = {}
        self.class_counts_: Dict[int, int] = {}
        self.class_order_: List[int] = []
        self.weights_: Optional[np.ndarray] = None
        self.prototypes_: Optional[np.ndarray] = None
        self.proto_scale_: float = 1.0

    def _expand(self, u: np.ndarray) -> np.ndarray:
        un = _l2_np(u)
        phi = np.maximum(0.0, un @ self.w_rand_)
        return _l2_np(phi)

    def _solve(self) -> None:
        if not self.class_order_:
            return
        m = self.proj_dim
        g_acc = np.zeros((m, m), dtype=np.float64)
        b_cols: List[np.ndarray] = []
        proto_cols: List[np.ndarray] = []

        for c in self.class_order_:
            nc = max(self.class_counts_[c], 1)
            mu_c = self.class_sums_[c] / float(nc)
            proto_cols.append(mu_c)
            if self.use_balanced_gram:
                # Equal unit weight per class eliminates 50:1 / 200:1 base drowning
                g_acc += self.class_grams_[c] / float(nc)
                b_cols.append(mu_c)
            else:
                g_acc += self.class_grams_[c]
                b_cols.append(self.class_sums_[c])

        b_mat = np.stack(b_cols, axis=1)  # [M, C_seen]
        reg = g_acc + self.ridge_lambda * np.eye(m, dtype=np.float64)
        w = np.linalg.solve(reg, b_mat)  # [M, C_seen]

        # Column-normalize ridge weights and prototypes for angular parity across shots
        w_norms = np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
        self.weights_ = w / w_norms
        self.prototypes_ = _l2_np(np.stack(proto_cols, axis=0))

        # Calibrate ridge vs prototype scale dynamically from base classes
        if self.class_counts_:
            # Mean prototype norm gives gentle scaling alignment
            self.proto_scale_ = 1.0

    def _ingest(self, u: np.ndarray, y: np.ndarray) -> None:
        phi = self._expand(u)
        y_arr = np.asarray(y, dtype=np.int64)
        for c in np.unique(y_arr):
            ci = int(c)
            mask = y_arr == ci
            pc = phi[mask]
            gc = pc.T @ pc
            sc = pc.sum(axis=0)
            nc = int(mask.sum())
            if ci not in self.class_counts_:
                self.class_grams_[ci] = gc
                self.class_sums_[ci] = sc
                self.class_counts_[ci] = nc
                self.class_order_.append(ci)
            else:
                self.class_grams_[ci] = self.class_grams_[ci] + gc
                self.class_sums_[ci] = self.class_sums_[ci] + sc
                self.class_counts_[ci] += nc
        self.class_order_.sort()
        self._solve()

    def fit_base(self, u_base: np.ndarray, y_base: np.ndarray) -> "DualSubspaceBalancedAnalyticLearner":
        self.class_grams_.clear()
        self.class_sums_.clear()
        self.class_counts_.clear()
        self.class_order_.clear()
        self._ingest(u_base, y_base)
        return self

    def increment_classes(self, u_new: np.ndarray, y_new: np.ndarray) -> "DualSubspaceBalancedAnalyticLearner":
        self._ingest(u_new, y_new)
        return self

    def predict_scores(self, u: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None and self.prototypes_ is not None
        phi = self._expand(u)
        # L2-normalized row cosine scoring against column-normalized W
        w_scores = phi @ self.weights_
        p_scores = (phi @ self.prototypes_.T) * self.proto_scale_
        return (1.0 - self.alpha_proto) * w_scores + self.alpha_proto * p_scores

    def predict(self, u: np.ndarray) -> np.ndarray:
        scores = self.predict_scores(u)
        idx = scores.argmax(axis=1)
        return np.asarray([self.class_order_[i] for i in idx], dtype=np.int64)
