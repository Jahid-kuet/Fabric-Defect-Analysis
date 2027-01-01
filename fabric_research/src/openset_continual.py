"""Open-Set Recognition (Ledoit-Wolf Mahalanobis + Energy + Weibull EVT),
asymmetric RMG cost-sensitive decision rule, and Replay-Free Few-Shot
Class-Incremental Learning (class-balanced analytic ridge expansion).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.special import logsumexp
from scipy.stats import weibull_min
from sklearn.covariance import LedoitWolf


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


class OpenSetDetector:
    """Calibrated Open-Set Defect Detector combining regularized Mahalanobis
    distance, free Energy score, and Weibull EVT tail probability.
    """

    def __init__(
        self,
        mahalanobis_weight: float = 0.6,
        energy_temp: float = 1.0,
        tail_fraction: float = 0.25,
        target_known_tpr: float = 0.95,
    ) -> None:
        self.mahalanobis_weight = float(mahalanobis_weight)
        self.energy_temp = float(energy_temp)
        self.tail_fraction = float(tail_fraction)
        self.target_known_tpr = float(target_known_tpr)

        self.class_ids_: Optional[np.ndarray] = None
        self.class_means_: Optional[np.ndarray] = None
        self.precision_: Optional[np.ndarray] = None
        self.maha_mu_: float = 0.0
        self.maha_std_: float = 1.0
        self.energy_mu_: float = 0.0
        self.energy_std_: float = 1.0
        self.weibull_params_: Optional[tuple[float, float, float]] = None
        self.ood_threshold_: float = 0.0

    def _compute_energy(self, logits: np.ndarray) -> np.ndarray:
        t = self.energy_temp
        return -t * logsumexp(logits / t, axis=1)

    def _compute_min_mahalanobis(self, z: np.ndarray) -> np.ndarray:
        assert self.class_means_ is not None and self.precision_ is not None
        dists = []
        for mu in self.class_means_:
            diff = z - mu[None, :]
            quad = np.einsum("ij,jk,ik->i", diff, self.precision_, diff)
            dists.append(np.sqrt(np.maximum(quad, 0.0)))
        return np.min(np.stack(dists, axis=1), axis=1)

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        logits: Optional[np.ndarray] = None,
        cal_embeddings: Optional[np.ndarray] = None,
        cal_labels: Optional[np.ndarray] = None,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "OpenSetDetector":
        z = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        self.class_ids_ = np.unique(y)

        means = []
        residuals = []
        for cid in self.class_ids_:
            zc = z[y == cid]
            mu = zc.mean(axis=0)
            means.append(mu)
            residuals.append(zc - mu[None, :])
        self.class_means_ = np.stack(means, axis=0)
        res_all = np.concatenate(residuals, axis=0)

        lw = LedoitWolf(assume_centered=True).fit(res_all)
        self.precision_ = lw.precision_

        # Calibration fold (falls back to train fold if separate cal set not passed)
        z_cal = np.asarray(cal_embeddings, dtype=np.float64) if cal_embeddings is not None else z
        maha_cal = self._compute_min_mahalanobis(z_cal)
        self.maha_mu_ = float(np.mean(maha_cal))
        self.maha_std_ = float(max(np.std(maha_cal), 1e-6))

        if cal_logits is not None or logits is not None:
            l_cal = np.asarray(cal_logits if cal_logits is not None else logits, dtype=np.float64)
            energy_cal = self._compute_energy(l_cal)
            self.energy_mu_ = float(np.mean(energy_cal))
            self.energy_std_ = float(max(np.std(energy_cal), 1e-6))
        else:
            l_cal = None
            energy_cal = np.zeros_like(maha_cal)
            self.energy_mu_, self.energy_std_ = 0.0, 1.0

        combined_cal = self._combine(maha_cal, energy_cal, has_logits=(l_cal is not None))

        # Fit shifted Weibull EVT distribution on upper tail of known calibration scores
        n_tail = max(10, int(round(len(combined_cal) * self.tail_fraction)))
        n_tail = min(n_tail, len(combined_cal))
        sorted_scores = np.sort(combined_cal)
        tail = sorted_scores[-n_tail:]
        tail_loc_anchor = float(tail[0] - 1e-4)
        shifted_tail = np.maximum(tail - tail_loc_anchor, 1e-6)
        try:
            c_shape, _, scale = weibull_min.fit(shifted_tail, floc=0.0)
            self.weibull_params_ = (float(np.clip(c_shape, 0.5, 10.0)), tail_loc_anchor, float(max(scale, 1e-4)))
        except Exception:
            self.weibull_params_ = (1.5, tail_loc_anchor, float(max(np.std(shifted_tail), 1e-3)))

        # Threshold accepting target_known_tpr of known calibration samples
        self.ood_threshold_ = float(np.quantile(combined_cal, self.target_known_tpr))
        return self

    def _combine(self, maha: np.ndarray, energy: np.ndarray, has_logits: bool) -> np.ndarray:
        z_m = (maha - self.maha_mu_) / self.maha_std_
        if not has_logits:
            return z_m
        z_e = (energy - self.energy_mu_) / self.energy_std_
        return self.mahalanobis_weight * z_m + (1.0 - self.mahalanobis_weight) * z_e

    def score(
        self, embeddings: np.ndarray, logits: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        z = np.asarray(embeddings, dtype=np.float64)
        maha = self._compute_min_mahalanobis(z)

        if logits is not None:
            l_arr = np.asarray(logits, dtype=np.float64)
            energy = self._compute_energy(l_arr)
            shifted = l_arr - l_arr.max(axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
            msp_ood = 1.0 - probs.max(axis=1)
            combined = self._combine(maha, energy, has_logits=True)
        else:
            energy = np.zeros_like(maha)
            msp_ood = maha
            combined = self._combine(maha, energy, has_logits=False)

        if self.weibull_params_ is not None:
            shape, loc, scale = self.weibull_params_
            weibull_p = weibull_min.cdf(np.maximum(combined - loc, 0.0), shape, loc=0.0, scale=scale)
        else:
            weibull_p = np.zeros_like(combined)

        return {
            "mahalanobis_min": maha,
            "energy": energy,
            "msp_ood": msp_ood,
            "combined_ood_score": combined,
            "weibull_unknown_prob": weibull_p,
        }

    def cost_sensitive_predict(
        self,
        probs: np.ndarray,
        ood_scores: np.ndarray,
        cost_fn: float = 5.0,
        cost_fp: float = 1.0,
        ood_threshold: Optional[float] = None,
        normal_class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Asymmetric RMG factory inspection decision rule.

        Flags sample as defective/reject (1) whenever EITHER:
            - OOD score exceeds threshold (novel/unknown defect), OR
            - Expected missed-defect cost exceeds false-alarm cost,
              i.e. P(defect) >= cost_fp / (cost_fn + cost_fp).
        """
        p = np.asarray(probs, dtype=np.float64)
        ood = np.asarray(ood_scores, dtype=np.float64)
        thr = self.ood_threshold_ if ood_threshold is None else float(ood_threshold)

        bayes_thr = float(cost_fp) / float(cost_fn + cost_fp)
        if normal_class_idx is not None and 0 <= normal_class_idx < p.shape[1]:
            p_defect = 1.0 - p[:, normal_class_idx]
        else:
            # When all classes are defect classes, use max-class uncertainty / high-severity proxy
            p_defect = p.max(axis=1)

        return ((p_defect >= bayes_thr) | (ood > thr)).astype(np.int64)


class AnalyticContinualLearner:
    """Replay-Free Few-Shot Class-Incremental Learner (RanPAC-style ridge solver).

    Stores ONLY the M x M Gram matrix G and per-class feature sums b_c — zero
    raw images from prior tasks are retained. Class-balanced column scaling
    prevents few-shot novel classes (K=1,5,10) from being overwhelmed by large
    base classes.
    """

    def __init__(
        self,
        in_dim: int,
        proj_dim: int = 1024,
        ridge_lambda: float = 10.0,
        seed: int = 42,
        class_balanced: bool = True,
    ) -> None:
        self.in_dim = int(in_dim)
        self.proj_dim = int(proj_dim)
        self.ridge_lambda = float(ridge_lambda)
        self.class_balanced = bool(class_balanced)

        rng = np.random.default_rng(int(seed))
        # Scaled random Gaussian projection (He-like variance)
        self.w_rand_ = rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(max(self.in_dim, 1)),
            size=(self.in_dim, self.proj_dim),
        ).astype(np.float64)

        self.gram_: np.ndarray = np.zeros((self.proj_dim, self.proj_dim), dtype=np.float64)
        self.class_sums_: Dict[int, np.ndarray] = {}
        self.class_counts_: Dict[int, int] = {}
        self.class_order_: list[int] = []
        self.weights_: Optional[np.ndarray] = None
        self.prototypes_: Optional[np.ndarray] = None

    def _expand(self, z: np.ndarray) -> np.ndarray:
        zn = _l2_normalize(np.asarray(z, dtype=np.float64))
        phi = np.maximum(0.0, zn @ self.w_rand_)
        return _l2_normalize(phi)

    def _solve(self) -> None:
        if not self.class_order_:
            return
        m = self.proj_dim
        if self.class_balanced:
            # Class-balanced prototype target matrix avoids 5-shot drowning by 500-shot base
            mean_count = float(np.mean([self.class_counts_[c] for c in self.class_order_]))
            b_cols = [
                (self.class_sums_[c] / max(self.class_counts_[c], 1)) * mean_count
                for c in self.class_order_
            ]
        else:
            b_cols = [self.class_sums_[c] for c in self.class_order_]
        b_mat = np.stack(b_cols, axis=1)  # [M, C_seen]
        reg = self.gram_ + self.ridge_lambda * np.eye(m, dtype=np.float64)
        w = np.linalg.solve(reg, b_mat)  # [M, C_seen]
        # Column-normalize for angular calibration parity between base and novel classes
        col_norms = np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
        self.weights_ = w / col_norms
        # Mean prototypes in expanded space for cosine fallback comparison
        proto_cols = [self.class_sums_[c] / max(self.class_counts_[c], 1) for c in self.class_order_]
        self.prototypes_ = _l2_normalize(np.stack(proto_cols, axis=0))

    def _ingest(self, z: np.ndarray, y: np.ndarray) -> None:
        phi = self._expand(z)
        y_arr = np.asarray(y, dtype=np.int64)
        self.gram_ += phi.T @ phi
        for c in np.unique(y_arr):
            ci = int(c)
            mask = y_arr == ci
            s = phi[mask].sum(axis=0)
            n = int(mask.sum())
            if ci not in self.class_sums_:
                self.class_sums_[ci] = s
                self.class_counts_[ci] = n
                self.class_order_.append(ci)
            else:
                self.class_sums_[ci] = self.class_sums_[ci] + s
                self.class_counts_[ci] += n
        self.class_order_.sort()
        self._solve()

    def fit_base(self, z_base: np.ndarray, y_base: np.ndarray) -> "AnalyticContinualLearner":
        self.gram_.fill(0.0)
        self.class_sums_.clear()
        self.class_counts_.clear()
        self.class_order_.clear()
        self._ingest(z_base, y_base)
        return self

    def increment_classes(self, z_new: np.ndarray, y_new: np.ndarray) -> "AnalyticContinualLearner":
        self._ingest(z_new, y_new)
        return self

    def predict_scores(self, z: np.ndarray, alpha_proto: float = 0.0) -> np.ndarray:
        assert self.weights_ is not None and self.prototypes_ is not None
        phi = self._expand(z)
        ridge_scores = phi @ self.weights_
        if alpha_proto > 0.0:
            proto_scores = phi @ self.prototypes_.T
            return (1.0 - alpha_proto) * ridge_scores + alpha_proto * proto_scores
        return ridge_scores

    def predict(self, z: np.ndarray, alpha_proto: float = 0.0) -> np.ndarray:
        scores = self.predict_scores(z, alpha_proto=alpha_proto)
        idx = scores.argmax(axis=1)
        return np.asarray([self.class_order_[i] for i in idx], dtype=np.int64)


def predict_frozen_prototype_mean(
    z_train_dict: Dict[int, np.ndarray],
    z_test: np.ndarray,
) -> np.ndarray:
    """Simple class-mean cosine prototype baseline (no ridge Gram matrix)."""
    classes = sorted(z_train_dict.keys())
    protos = _l2_normalize(np.stack([np.mean(z_train_dict[c], axis=0) for c in classes], axis=0))
    zn = _l2_normalize(np.asarray(z_test, dtype=np.float64))
    sims = zn @ protos.T
    return np.asarray([classes[i] for i in sims.argmax(axis=1)], dtype=np.int64)
