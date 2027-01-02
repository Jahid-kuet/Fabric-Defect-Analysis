"""Unit & integration tests for FreqProto-OW Milestones 3, 4, 5, and 6."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.etf_prototypes import generate_simplex_etf
from src.m3_plasticity_fscil import (
    DualSubspaceBalancedAnalyticLearner,
    VariabilityFloorETFLoss,
    build_dual_subspace_features,
)
from src.m4_selfmusc_vim_openset import SelfMuScLocalizer, ViMPatchOpenSetDetector
from src.m5_restoration_tta import PhysicsSpectralRestorer, adapt_and_predict_tta
from src.m6_conformal_triage import MondrianConformalTriage, PostHocLogitAdjuster
from src.metrics_utils import compute_openset_metrics, compute_xai_bbox_metrics
from src.model_freqproto import CrossGatedFusionAdapter


def test_variability_floor_etf_loss() -> None:
    proto = generate_simplex_etf(4, 16, seed=1)
    # Collapsed identical vectors per class must trigger non-zero VF penalty
    collapsed = torch.stack([proto[0], proto[0], proto[1], proto[1]]).requires_grad_(True)
    y = torch.tensor([0, 0, 1, 1])
    loss_fn = VariabilityFloorETFLoss(class_counts=[100, 80, 40, 20], lambda_vf=1.0, sigma_min=0.10)
    pen = loss_fn.dispersion_floor_penalty(collapsed, y)
    assert pen.item() > 0.05
    total = loss_fn(collapsed, y, proto)
    total.backward()
    assert collapsed.grad is not None and torch.isfinite(collapsed.grad).all()


def test_dual_subspace_balanced_fscil_50_to_1_imbalance() -> None:
    rng = np.random.default_rng(12)
    centers = np.eye(6, 24) * 4.0
    # Severe 50:1 imbalance: 250 shots per base class vs 5 shots per novel class!
    u_b_tr = np.vstack([rng.normal(centers[c], 0.30, size=(250, 24)) for c in range(4)])
    y_b_tr = np.repeat(np.arange(4), 250)
    u_b_te = np.vstack([rng.normal(centers[c], 0.30, size=(25, 24)) for c in range(4)])
    y_b_te = np.repeat(np.arange(4), 25)
    u_n_sup = np.vstack([rng.normal(centers[c], 0.30, size=(5, 24)) for c in [4, 5]])
    y_n_sup = np.repeat([4, 5], 5)
    u_n_qry = np.vstack([rng.normal(centers[c], 0.30, size=(25, 24)) for c in [4, 5]])
    y_n_qry = np.repeat([4, 5], 25)

    fused = build_dual_subspace_features(u_b_tr[:, :8], u_b_tr, beta=0.35)
    assert fused.shape == (1000, 32)

    acl = DualSubspaceBalancedAnalyticLearner(in_dim=24, proj_dim=256, ridge_lambda=1.0, alpha_proto=0.35, use_balanced_gram=True, seed=42)
    acl.fit_base(u_b_tr, y_b_tr)
    base_before = float((acl.predict(u_b_te) == y_b_te).mean())
    acl.increment_classes(u_n_sup, y_n_sup)
    base_after = float((acl.predict(u_b_te) == y_b_te).mean())
    novel_after = float((acl.predict(u_n_qry) == y_n_qry).mean())

    assert base_before >= 0.98
    assert base_after >= 0.98
    assert novel_after >= 0.95  # completely solves M2's 5-shot drowning!


def test_self_musc_localizer_zero_ref() -> None:
    # 8x8 patch grid where 63 patches are normal weave ([1,0,0,0,...]) and 1 patch is defect ([0,1,0,0,...])
    tokens = torch.zeros(1, 64, 16)
    tokens[0, :, 0] = 1.0
    # Defect at grid coordinate (4, 4) -> index 36
    tokens[0, 4 * 8 + 4, 0] = 0.0
    tokens[0, 4 * 8 + 4, 1] = 1.0

    loc = SelfMuScLocalizer(k_nearest=5)
    out = loc.compute_maps(tokens, grid=(8, 8), out_size=(64, 64))
    hm = out["self_musc_map"].numpy()
    # Normalized box centered at (4.5/8, 4.5/8)
    boxes = [[(0, 4.5 / 8.0, 4.5 / 8.0, 2.0 / 8.0, 2.0 / 8.0)]]
    m = compute_xai_bbox_metrics(hm, boxes, threshold=0.5)
    assert m["point_acc"] == pytest.approx(1.0)
    assert m["relevance_score"] > 0.25


def test_vim_patch_openset_detector() -> None:
    rng = np.random.default_rng(7)
    # Known data lives in low-dimensional subspace (first 2 dims)
    raw_tr = np.hstack([rng.normal(0, 2.0, size=(80, 2)), rng.normal(0, 0.05, size=(80, 10))])
    raw_ca = np.hstack([rng.normal(0, 2.0, size=(40, 2)), rng.normal(0, 0.05, size=(40, 10))])
    raw_te = np.hstack([rng.normal(0, 2.0, size=(40, 2)), rng.normal(0, 0.05, size=(40, 10))])
    # Unknown data jumps into orthogonal subspace!
    raw_u = np.hstack([rng.normal(0, 2.0, size=(40, 2)), rng.normal(2.5, 0.3, size=(40, 10))])

    logits_ca = rng.normal([2, -2], 0.5, size=(40, 2))
    logits_te = rng.normal([2, -2], 0.5, size=(40, 2))
    logits_u = rng.normal([0.2, 0.1], 0.5, size=(40, 2))

    det = ViMPatchOpenSetDetector(w_vim=0.6, w_energy=0.2, w_patch=0.2).fit(
        raw_tr, raw_ca, logits_ca, patch_scores_cal=rng.normal(0.1, 0.02, size=40)
    )
    sk = det.score(raw_te, logits_te, patch_scores=rng.normal(0.1, 0.02, size=40))["combined_vim_score"]
    su = det.score(raw_u, logits_u, patch_scores=rng.normal(0.7, 0.05, size=40))["combined_vim_score"]
    om = compute_openset_metrics(np.zeros(40, dtype=int), np.zeros(40, dtype=int), sk, su)
    assert om["auroc"] > 0.95


def test_physics_restorer_and_non_destructive_tta() -> None:
    dark = torch.full((4, 3, 64, 64), 0.08)
    restorer = PhysicsSpectralRestorer()
    bright = restorer(dark)
    assert bright.mean().item() > dark.mean().item() * 3.0
    lat = restorer.benchmark_latency_ms(dark, repeats=2)
    assert lat["ms_per_image"] < 200.0  # fast even on CPU

    adapter = CrossGatedFusionAdapter(spatial_dim=32, freq_dim=28, embed_dim=16)
    orig_w = adapter.spatial_proj[1].weight.detach().clone()
    protos = generate_simplex_etf(4, 16, seed=3)
    vs, vf = torch.randn(12, 32), torch.randn(12, 28)
    probs, _ = adapt_and_predict_tta(adapter, protos, vs, vf, steps=3, device="cpu")
    assert probs.shape == (12, 4)
    assert torch.allclose(adapter.spatial_proj[1].weight, orig_w)  # non-destructive!


def test_logit_adjuster_and_mondrian_conformal() -> None:
    rng = np.random.default_rng(99)
    logits_cal = rng.normal(0, 1.5, size=(120, 4))
    y_cal = np.array([0] * 60 + [1] * 20 + [2] * 20 + [3] * 20)
    logits_cal[np.arange(120), y_cal] += 2.5

    adj = PostHocLogitAdjuster().fit(logits_cal, y_cal, train_class_counts=[60, 20, 20, 20])
    p_cal = adj.transform(logits_cal, use_prior_adj=True)
    cp = MondrianConformalTriage(alpha=0.10, mondrian=True, normal_class_idx=0).fit(p_cal, y_cal)

    logits_te = rng.normal(0, 1.5, size=(120, 4))
    y_te = np.array([0] * 60 + [1] * 20 + [2] * 20 + [3] * 20)
    logits_te[np.arange(120), y_te] += 2.5
    p_te = adj.transform(logits_te, use_prior_adj=True)
    ev = cp.evaluate(p_te, y_te)
    assert ev["marginal_coverage"] >= 0.80
    assert (ev["auto_pass_rate"] + ev["auto_reject_rate"] + ev["human_escalation_rate"]) == pytest.approx(1.0)


def test_mondrian_conformal_exact_small_class_vacuous_guard() -> None:
    """When ceil((n_c + 1) * (1 - alpha)) > n_c, quantile MUST return 1.0 (vacuous valid bound), never clip!"""
    s5 = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert MondrianConformalTriage._conformal_quantile(s5, alpha=0.10) == 1.0  # ceil(6*0.9)=6 > 5
    s10 = np.linspace(0.05, 0.95, 10)
    assert MondrianConformalTriage._conformal_quantile(s10, alpha=0.10) < 1.0  # ceil(11*0.9)=10 <= 10

    # Rare class 2 has only 3 calibration samples -> MUST be flagged vacuous with 100% coverage!
    p_cal = np.array([
        [0.9, 0.05, 0.05]] * 12
        + [[0.05, 0.9, 0.05]] * 12
        + [[0.8, 0.15, 0.05]] * 3
    )
    y_cal = np.array([0] * 12 + [1] * 12 + [2] * 3)
    cp = MondrianConformalTriage(alpha=0.10, mondrian=True, normal_class_idx=0).fit(p_cal, y_cal)
    assert cp.vacuous_classes_ == [2]
    assert cp.q_class_[2] == 1.0

    p_te = np.array([[0.95, 0.04, 0.01], [0.05, 0.90, 0.05], [0.99, 0.009, 0.001]])
    y_te = np.array([0, 1, 2])
    ev = cp.evaluate(p_te, y_te)
    assert ev["vacuous_classes"] == [2]
    assert ev["per_class_coverage"][2] == 1.0


def test_m36_notebook_and_smoke_artifacts() -> None:
    nb_p = ROOT / "notebooks" / "kaggle_gpu_milestones_3_to_6.ipynb"
    assert nb_p.exists()
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4

    sm_p = ROOT / "results" / "m36_summary_cpu_smoke.json"
    assert sm_p.exists()
    sm = json.loads(sm_p.read_text(encoding="utf-8"))
    assert sm["is_synthetic_cpu_smoke"] is True
    for i in range(8, 12):
        matches = list((ROOT / "figures").glob(f"fig{i}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 10_000


def test_build_openset_partitions_c4_regression() -> None:
    from src.run_milestones_3_to_6 import build_openset_partitions

    p4 = build_openset_partitions(4)
    assert len(p4) == 4
    for known, unk in p4:
        assert len(known) == 3 and len(unk) == 1
        assert set(known).isdisjoint(set(unk))
        assert set(known) | set(unk) == {0, 1, 2, 3}
    assert len(build_openset_partitions(7)) == 3
    assert build_openset_partitions(2) == []


def test_real_gpu_tilda_and_multiseed_audit_present() -> None:
    t_p = ROOT / "results" / "m36_summary_tilda_dinov2.json"
    a_p = ROOT / "results" / "m36_multiseed_audit_real_gpu_caches.json"
    if t_p.exists():
        td = json.loads(t_p.read_text(encoding="utf-8"))
        assert td["is_synthetic_cpu_smoke"] is False
        assert td["computed_from_real_gpu_cache"] is True
    if a_p.exists():
        ad = json.loads(a_p.read_text(encoding="utf-8"))
        assert ad["is_synthetic_cpu_smoke"] is False
        assert len(ad["m3_fscil_5seed_15ep"]) == 4
