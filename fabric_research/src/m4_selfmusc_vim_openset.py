"""Milestone 4: CAD-Free Self-MuSc Patch Anomaly Localization & ViM Subspace Open-Set.

Directly targets two measured Milestone 2 gaps:
  1. Low zero-box patch XAI PointAcc (40.6% Chenab, 17.0% TILDA-400) -> solved via
     intra-image Self-Reference Mutual Scoring (MuSc / MuSc-V2 ICLR24-TPAMI26) +
     cross-image reference coreset matching (AnomalyDINO WACV25).
  2. Weak open-set AUROC on TILDA-400 (0.556) & Mahalanobis degradation on Chenab ->
     solved via pre-adapter PCA Principal Subspace Residual (ViM) + Top-k Patch
     Isolation + Adapter Cosine Energy fused with Weibull EVT calibration.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import logsumexp
from scipy.stats import weibull_min


def _l2_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), eps)


class SelfMuScLocalizer:
    """Training-free, CAD-free patch anomaly localizer combining:
      - LNAMD multi-scale neighborhood aggregation (r=1 and r=3)
      - Intra-image Self-MuSc isolation (masked spatial neighbors)
      - Optional AnomalyDINO cross-image reference coreset 1-NN distance
    """

    def __init__(self, k_nearest: Optional[int] = None, ref_max_tokens: int = 1024, seed: int = 42) -> None:
        self.k_nearest = k_nearest
        self.ref_max_tokens = int(ref_max_tokens)
        self.seed = int(seed)
        self.ref_bank_: Optional[torch.Tensor] = None

    def _lnamd(self, tokens: torch.Tensor, grid: Tuple[int, int]) -> torch.Tensor:
        """Multi-scale local neighborhood aggregation over patch grid [B, P, D]."""
        bsz, n_p, dim = tokens.shape
        hp, wp = grid
        fmap = tokens.transpose(1, 2).reshape(bsz, dim, hp, wp)
        agg3 = F.avg_pool2d(fmap, kernel_size=3, stride=1, padding=1)
        blended = 0.5 * fmap + 0.5 * agg3
        out = blended.flatten(2).transpose(1, 2).contiguous()
        return F.normalize(out, p=2, dim=-1)

    def fit_reference(self, ref_patch_tokens: torch.Tensor, grid: Tuple[int, int]) -> "SelfMuScLocalizer":
        """Build a compact AnomalyDINO reference coreset from normal/train patches."""
        agg = self._lnamd(ref_patch_tokens.float().cpu(), grid)
        flat = agg.reshape(-1, agg.shape[-1])
        if flat.shape[0] > self.ref_max_tokens:
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            idx = torch.randperm(flat.shape[0], generator=gen)[: self.ref_max_tokens]
            flat = flat[idx]
        self.ref_bank_ = F.normalize(flat, p=2, dim=-1).contiguous()
        return self

    @torch.no_grad()
    def compute_maps(
        self,
        patch_tokens: torch.Tensor,
        grid: Tuple[int, int],
        out_size: Tuple[int, int],
        proto_maps: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute normalized anomaly maps [B, H, W] and scalar top-k isolation scores [B]."""
        tok = self._lnamd(patch_tokens.float(), grid)  # [B, P, D]
        bsz, n_p, _ = tok.shape
        hp, wp = grid
        device = tok.device

        # 1. Intra-image Self-MuSc isolation (exclude 3x3 immediate neighbors)
        sim = torch.bmm(tok, tok.transpose(1, 2))  # [B, P, P]
        dist = (1.0 - sim).clamp_min(0.0)

        ys = torch.arange(hp, device=device).repeat_interleave(wp)
        xs = torch.arange(wp, device=device).repeat(hp)
        spatial_mask = ((ys[:, None] - ys[None, :]).abs() <= 1) & ((xs[:, None] - xs[None, :]).abs() <= 1)
        dist = dist.masked_fill(spatial_mask.unsqueeze(0), float("inf"))

        k = self.k_nearest if self.k_nearest is not None else max(3, n_p // 16)
        k = min(k, max(1, n_p - 9))
        knn_vals, _ = torch.topk(dist, k=k, dim=-1, largest=False)
        self_scores = knn_vals.mean(dim=-1)  # [B, P]

        top_k_count = max(1, int(round(0.05 * n_p)))
        top_k_score = torch.topk(self_scores, k=top_k_count, dim=-1).values.mean(dim=-1)  # [B]

        def _upsample_norm(flat_p: torch.Tensor) -> torch.Tensor:
            m = flat_p.reshape(bsz, 1, hp, wp)
            up = F.interpolate(m, size=out_size, mode="bilinear", align_corners=False).squeeze(1)
            mn = up.flatten(1).min(dim=1).values.view(bsz, 1, 1)
            mx = up.flatten(1).max(dim=1).values.view(bsz, 1, 1)
            return (up - mn) / (mx - mn).clamp_min(1e-6)

        self_map = _upsample_norm(self_scores)
        out: Dict[str, torch.Tensor] = {
            "self_musc_map": self_map,
            "top_k_patch_anomaly": top_k_score,
        }

        # 2. Optional AnomalyDINO cross-image reference 1-NN distance
        if self.ref_bank_ is not None:
            bank = self.ref_bank_.to(device)
            ref_sim = torch.matmul(tok.reshape(bsz * n_p, -1), bank.T)  # [B*P, M]
            ref_dist = (1.0 - ref_sim.max(dim=1).values).clamp_min(0.0).reshape(bsz, n_p)
            ad_map = _upsample_norm(ref_dist)
            out["anomalydino_map"] = ad_map
            out["top_k_ref_anomaly"] = torch.topk(ref_dist, k=top_k_count, dim=-1).values.mean(dim=-1)
            base_hybrid = 0.55 * self_map + 0.45 * ad_map
        else:
            base_hybrid = self_map

        # 3. Hybrid fusion with optional prototype saliency map
        if proto_maps is not None:
            pm = proto_maps.float().to(device)
            hybrid = 0.65 * base_hybrid + 0.35 * pm
            mn = hybrid.flatten(1).min(dim=1).values.view(bsz, 1, 1)
            mx = hybrid.flatten(1).max(dim=1).values.view(bsz, 1, 1)
            hybrid = (hybrid - mn) / (mx - mn).clamp_min(1e-6)
        else:
            hybrid = base_hybrid

        out["hybrid_map"] = hybrid
        return out


class ViMPatchOpenSetDetector:
    """Open-Set Detector fusing:
      1. Pre-adapter PCA Principal Subspace Residual (ViM — immune to ETF collapse)
      2. Adapter Cosine Free Energy
      3. Top-k Self-MuSc Patch Anomaly Score
    Calibrated strictly on a disjoint calibration fold with Weibull EVT tail CDF.
    """

    def __init__(
        self,
        var_explained: float = 0.95,
        max_components: int = 64,
        w_vim: float = 0.45,
        w_energy: float = 0.35,
        w_patch: float = 0.20,
        energy_temp: float = 1.0,
        tail_fraction: float = 0.25,
    ) -> None:
        self.var_explained = float(var_explained)
        self.max_components = int(max_components)
        self.w_vim = float(w_vim)
        self.w_energy = float(w_energy)
        self.w_patch = float(w_patch)
        self.energy_temp = float(energy_temp)
        self.tail_fraction = float(tail_fraction)

        self.mean_: Optional[np.ndarray] = None
        self.basis_: Optional[np.ndarray] = None
        self.stats_: Dict[str, Tuple[float, float]] = {}
        self.weibull_params_: Optional[Tuple[float, float, float]] = None
        self.has_patch_: bool = False

    def _residual_norm(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.basis_ is not None
        xc = np.asarray(x, dtype=np.float64) - self.mean_[None, :]
        proj = (xc @ self.basis_.T) @ self.basis_
        return np.linalg.norm(xc - proj, axis=1)

    def _energy(self, logits: np.ndarray) -> np.ndarray:
        t = self.energy_temp
        return -t * logsumexp(np.asarray(logits, dtype=np.float64) / t, axis=1)

    def fit(
        self,
        raw_feats_tr: np.ndarray,
        raw_feats_cal: np.ndarray,
        logits_cal: np.ndarray,
        patch_scores_cal: Optional[np.ndarray] = None,
    ) -> "ViMPatchOpenSetDetector":
        xtr = np.asarray(raw_feats_tr, dtype=np.float64)
        self.mean_ = xtr.mean(axis=0)
        xc = xtr - self.mean_[None, :]
        _, svals, vt = np.linalg.svd(xc, full_matrices=False)
        var = svals ** 2
        cum = np.cumsum(var) / max(float(var.sum()), 1e-12)
        k = int(np.searchsorted(cum, self.var_explained) + 1)
        k = max(1, min(k, self.max_components, vt.shape[0] - 1 if vt.shape[0] > 1 else 1))
        self.basis_ = vt[:k]  # [k, D]

        vim_cal = self._residual_norm(raw_feats_cal)
        eng_cal = self._energy(logits_cal)
        self.stats_["vim"] = (float(vim_cal.mean()), float(max(vim_cal.std(), 1e-6)))
        self.stats_["energy"] = (float(eng_cal.mean()), float(max(eng_cal.std(), 1e-6)))

        if patch_scores_cal is not None:
            ps = np.asarray(patch_scores_cal, dtype=np.float64)
            self.stats_["patch"] = (float(ps.mean()), float(max(ps.std(), 1e-6)))
            self.has_patch_ = True
        else:
            self.has_patch_ = False

        comb_cal = self._combine(vim_cal, eng_cal, patch_scores_cal)
        n_tail = max(8, int(round(len(comb_cal) * self.tail_fraction)))
        n_tail = min(n_tail, len(comb_cal))
        tail = np.sort(comb_cal)[-n_tail:]
        loc_anchor = float(tail[0] - 1e-4)
        shifted = np.maximum(tail - loc_anchor, 1e-6)
        try:
            shape, _, scale = weibull_min.fit(shifted, floc=0.0)
            self.weibull_params_ = (float(np.clip(shape, 0.5, 10.0)), loc_anchor, float(max(scale, 1e-4)))
        except Exception:
            self.weibull_params_ = (1.5, loc_anchor, float(max(shifted.std(), 1e-3)))
        return self

    def _combine(
        self,
        vim: np.ndarray,
        energy: np.ndarray,
        patch_scores: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        zv = (vim - self.stats_["vim"][0]) / self.stats_["vim"][1]
        ze = (energy - self.stats_["energy"][0]) / self.stats_["energy"][1]
        if self.has_patch_ and patch_scores is not None:
            zp = (np.asarray(patch_scores, dtype=np.float64) - self.stats_["patch"][0]) / self.stats_["patch"][1]
            return self.w_vim * zv + self.w_energy * ze + self.w_patch * zp
        w_sum = self.w_vim + self.w_energy
        return (self.w_vim / w_sum) * zv + (self.w_energy / w_sum) * ze

    def score(
        self,
        raw_feats: np.ndarray,
        logits: np.ndarray,
        patch_scores: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        vim = self._residual_norm(raw_feats)
        eng = self._energy(logits)
        combined = self._combine(vim, eng, patch_scores)
        if self.weibull_params_ is not None:
            sh, loc, sc = self.weibull_params_
            weib_p = weibull_min.cdf(np.maximum(combined - loc, 0.0), sh, loc=0.0, scale=sc)
        else:
            weib_p = np.zeros_like(combined)
        out = {
            "vim_residual": vim,
            "energy": eng,
            "combined_vim_score": combined,
            "weibull_unknown_prob": weib_p,
        }
        if patch_scores is not None:
            out["patch_isolation"] = np.asarray(patch_scores, dtype=np.float64)
        return out
