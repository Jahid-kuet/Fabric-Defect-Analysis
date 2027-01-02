"""Milestone 6: Post-Hoc Logit Adjustment & Mondrian Conformal 3-Way Factory Triage.

Addresses imbalanced long-tail calibration (e.g., AITEX 17.6x imbalance) and
provides finite-sample class-conditional coverage guarantees for industrial QA:
  - AUTO_PASS:         C(x) == {normal}
  - AUTO_REJECT:       |C(x)| == 1 (confident defect -> automated reject/log)
  - HUMAN_QA_ESCALATE: |C(x)| > 1 (ambiguous) OR |C(x)| == 0 (novel/OOD)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import f1_score


class PostHocLogitAdjuster:
    """Temperature scaling + Menon et al. class-prior logit adjustment (no retraining)."""

    def __init__(self, gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0)) -> None:
        self.gamma_grid = tuple(float(g) for g in gamma_grid)
        self.temperature_: float = 1.0
        self.gamma_: float = 0.0
        self.log_prior_: Optional[np.ndarray] = None

    @staticmethod
    def _nll(logits: np.ndarray, y: np.ndarray, temp: float) -> float:
        scaled = logits / max(temp, 1e-4)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        log_p = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-np.mean(log_p[np.arange(len(y)), y]))

    def fit(
        self,
        logits_cal: np.ndarray,
        y_cal: np.ndarray,
        train_class_counts: Sequence[int],
    ) -> "PostHocLogitAdjuster":
        l_cal = np.asarray(logits_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.int64)
        counts = np.asarray(train_class_counts, dtype=np.float64)
        priors = np.maximum(counts / np.maximum(counts.sum(), 1.0), 1e-8)
        self.log_prior_ = np.log(priors)

        res = minimize_scalar(
            lambda t: self._nll(l_cal, y, float(t)),
            bounds=(0.1, 10.0),
            method="bounded",
        )
        self.temperature_ = float(res.x) if res.success else 1.0

        best_gamma = 0.0
        best_f1 = -1.0
        for g in self.gamma_grid:
            adj = (l_cal / self.temperature_) - g * self.log_prior_[None, :]
            f1 = float(f1_score(y, adj.argmax(axis=1), average="macro", zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_gamma = g
        self.gamma_ = best_gamma
        return self

    def transform(self, logits: np.ndarray, use_prior_adj: bool = True) -> np.ndarray:
        l_arr = np.asarray(logits, dtype=np.float64) / max(self.temperature_, 1e-4)
        if use_prior_adj and self.log_prior_ is not None:
            l_arr = l_arr - self.gamma_ * self.log_prior_[None, :]
        return softmax(l_arr, axis=1)


class MondrianConformalTriage:
    """Exact finite-sample Marginal & Class-Conditional (Mondrian) Split Conformal
    prediction mapped to a 3-way garment-factory QA triage policy.
    """

    def __init__(self, alpha: float = 0.10, mondrian: bool = True, normal_class_idx: Optional[int] = None) -> None:
        self.alpha = float(alpha)
        self.mondrian = bool(mondrian)
        self.normal_class_idx = normal_class_idx
        self.q_global_: float = 1.0
        self.q_class_: Dict[int, float] = {}
        self.vacuous_classes_: List[int] = []

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.0
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        # Exact finite-sample guard: when (n+1)*(1-alpha) > n, return valid vacuous bound 1.0 (NEVER clip!)
        if k > n:
            return 1.0
        k = max(k, 1)
        return float(np.sort(scores)[k - 1])

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "MondrianConformalTriage":
        p = np.asarray(probs_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.int64)
        nonconf = 1.0 - p[np.arange(len(y)), y]
        self.q_global_ = self._conformal_quantile(nonconf, self.alpha)

        self.q_class_.clear()
        self.vacuous_classes_ = []
        for c in range(p.shape[1]):
            sc = nonconf[y == c]
            n_c = len(sc)
            if n_c == 0 or int(np.ceil((n_c + 1) * (1.0 - self.alpha))) > n_c:
                self.q_class_[c] = 1.0
                self.vacuous_classes_.append(int(c))
            else:
                self.q_class_[c] = self._conformal_quantile(sc, self.alpha)
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """Return boolean prediction-set matrix [N, C] where True means class is in C(x)."""
        p = np.asarray(probs, dtype=np.float64)
        n, num_c = p.shape
        sets = np.zeros((n, num_c), dtype=bool)
        if self.mondrian:
            for c in range(num_c):
                qc = self.q_class_.get(c, self.q_global_)
                sets[:, c] = (1.0 - p[:, c]) <= qc
        else:
            sets = (1.0 - p) <= self.q_global_
        return sets

    def evaluate(self, probs_test: np.ndarray, y_test: np.ndarray) -> Dict[str, object]:
        p = np.asarray(probs_test, dtype=np.float64)
        y = np.asarray(y_test, dtype=np.int64)
        sets = self.predict_sets(p)
        set_sizes = sets.sum(axis=1)

        covered = sets[np.arange(len(y)), y]
        marginal_cov = float(covered.mean())

        per_class_cov: Dict[int, float] = {}
        for c in sorted(np.unique(y).tolist()):
            mask = y == c
            per_class_cov[int(c)] = float(covered[mask].mean())
        worst_cov = float(min(per_class_cov.values())) if per_class_cov else float("nan")

        # 3-way factory QA triage policy
        auto_pass = 0
        auto_reject = 0
        human_escalate = 0
        auto_errors = 0
        auto_total = 0

        for i in range(len(y)):
            sz = int(set_sizes[i])
            if sz == 1:
                pred_c = int(np.argmax(sets[i]))
                auto_total += 1
                if pred_c != int(y[i]):
                    auto_errors += 1
                if self.normal_class_idx is not None and pred_c == self.normal_class_idx:
                    auto_pass += 1
                else:
                    auto_reject += 1
            else:
                human_escalate += 1

        n = max(len(y), 1)
        return {
            "alpha": self.alpha,
            "mondrian": self.mondrian,
            "q_global": round(self.q_global_, 6),
            "vacuous_classes": list(self.vacuous_classes_),
            "marginal_coverage": marginal_cov,
            "worst_class_coverage": worst_cov,
            "per_class_coverage": per_class_cov,
            "avg_set_size": float(set_sizes.mean()),
            "auto_pass_rate": float(auto_pass / n),
            "auto_reject_rate": float(auto_reject / n),
            "auto_resolved_rate": float(auto_total / n),
            "human_escalation_rate": float(human_escalate / n),
            "auto_error_rate": float(auto_errors / max(auto_total, 1)),
        }
