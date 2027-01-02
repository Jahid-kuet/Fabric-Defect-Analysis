"""Local-CPU Completion & 5-Seed Statistical Audit from Real Kaggle GPU FP16 Caches.

Zero GPU required! Uses the cached real-GPU DINOv2-ViT-S/14 & ResNet-50 embeddings:
  - `results/feature_cache_tilda_dinov2_vits14.npz` (400 x 384, 4 balanced classes, patch tokens)
  - `results/feature_cache_chenab_dinov2_vits14.npz`
  - `results/feature_cache_chenab_resnet50.npz`
  - `results/feature_cache_aitex_dinov2_vits14.npz`

Outputs:
  1. `results/m36_summary_tilda_dinov2.json` & `results/m36_tables_tilda_dinov2.csv`
     (completes the 4th dataset skipped on Kaggle due to the fixed C=4 partition bug!)
  2. `results/m36_multiseed_audit_real_gpu_caches.json`
     (5-seed paired Wilcoxon + 10k sign-flip + 95% bootstrap CI + Holm-Bonferroni
      across M3 FSCIL, M3 Cross-Domain, M4 Open-Set, and M6 Mondrian vs Marginal!)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.m3_plasticity_fscil import (
    DualSubspaceBalancedAnalyticLearner,
    build_dual_subspace_features,
)
from src.m4_selfmusc_vim_openset import SelfMuScLocalizer, ViMPatchOpenSetDetector
from src.m6_conformal_triage import MondrianConformalTriage, PostHocLogitAdjuster
from src.metrics_utils import (
    compute_classification_metrics,
    compute_continual_metrics,
    compute_openset_metrics,
    holm_bonferroni,
)
from src.openset_continual import (
    AnalyticContinualLearner,
    OpenSetDetector,
    predict_frozen_prototype_mean,
)
from src.run_milestones_3_to_6 import (
    _safe_half_split,
    _softmax_np,
    build_openset_partitions,
    train_vf_or_base_adapter,
)

RESULTS_DIR = ROOT / "results"


def _load_cache(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        v_sp = torch.from_numpy(d["v_spatial"].astype(np.float32))
        v_fr = torch.from_numpy(d["v_freq"].astype(np.float32))
        y_np = d["labels"].astype(np.int64)
        names = [str(x) for x in d["class_names"].tolist()]
        pt = torch.from_numpy(d["patch_tokens_sub"].astype(np.float32)) if "patch_tokens_sub" in d.files else None
        pg = tuple(int(x) for x in d["patch_grid"].tolist()) if "patch_grid" in d.files else (16, 16)
    raw_cat = F.normalize(torch.cat([v_sp, v_fr], dim=1), p=2, dim=1).numpy()
    return {
        "v_sp": v_sp,
        "v_fr": v_fr,
        "y_np": y_np,
        "y_t": torch.from_numpy(y_np),
        "names": names,
        "num_classes": len(names),
        "counts": [int((y_np == c).sum()) for c in range(len(names))],
        "raw_cat": raw_cat,
        "pt_sub": pt,
        "patch_grid": pg,
        "n": int(len(y_np)),
    }


def _paired_stats(a_vals: Sequence[float], b_vals: Sequence[float], n_perm: int = 10_000, n_boot: int = 10_000, seed: int = 42) -> Dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    if np.allclose(diff, 0.0):
        pw = 1.0
    else:
        try:
            pw = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        except ValueError:
            pw = 1.0
    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    p_sf = float((np.sum(np.abs((signs * diff[None, :]).mean(axis=1)) >= abs(obs) - 1e-12) + 1.0) / (n_perm + 1.0))
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diff[idx].mean(axis=1)
    return {
        "n_pairs": int(n),
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "mean_diff_a_minus_b": round(obs, 5),
        "std_diff": round(float(diff.std()), 5),
        "boot_ci95_diff": [round(float(np.quantile(bm, 0.025)), 5), round(float(np.quantile(bm, 0.975)), 5)],
        "p_wilcoxon": round(pw, 6),
        "p_signflip": round(p_sf, 6),
    }


def _compute_patch_iso(cache: Dict[str, Any], tr_idx: np.ndarray, device: torch.device) -> Optional[np.ndarray]:
    pt = cache["pt_sub"]
    if pt is None or len(pt) < cache["n"]:
        return None
    normal_idx = cache["names"].index("normal") if "normal" in cache["names"] else None
    ref_sel = tr_idx[: min(len(tr_idx), 120)]
    if normal_idx is not None:
        norm_tr = [int(i) for i in tr_idx if int(cache["y_np"][i]) == normal_idx]
        if len(norm_tr) >= 4:
            ref_sel = np.asarray(norm_tr[: min(len(norm_tr), 120)])
    loc = SelfMuScLocalizer(ref_max_tokens=1024, seed=42).fit_reference(pt[ref_sel], cache["patch_grid"])
    out = np.zeros(cache["n"], dtype=np.float64)
    for i in range(0, cache["n"], 64):
        mp = loc.compute_maps(pt[i : i + 64].to(device), cache["patch_grid"], out_size=(224, 224))
        out[i : i + 64] = mp["top_k_patch_anomaly"].cpu().numpy()
    return out


def run_tilda_completion(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=== [Part A] Completing TILDA-400 (DINOv2-ViT-S/14) M3/M4/M6 from Real-GPU Cache ===")
    c = _load_cache(RESULTS_DIR / "feature_cache_tilda_dinov2_vits14.npz")
    y_np, names, num_c = c["y_np"], c["names"], c["num_classes"]
    minority = sorted(range(num_c), key=lambda k: c["counts"][k])[:2]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
    tr_idx, ev_idx = next(sss1.split(np.arange(c["n"]), y_np))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=142)
    cal_r, te_r = next(sss2.split(np.arange(len(ev_idx)), y_np[ev_idx]))
    cal_idx, te_idx = ev_idx[cal_r], ev_idx[te_r]
    val_adj_idx, cal_cp_idx = _safe_half_split(cal_idx, y_np, seed=242)

    ad_m3, pr_m3 = train_vf_or_base_adapter(
        c["v_sp"][tr_idx], c["v_fr"][tr_idx], c["y_t"][tr_idx], num_c,
        seed=42, device=device, epochs=35, lambda_vf=0.5, sigma_min=0.08,
    )

    @torch.no_grad()
    def _emb_log(ad: nn.Module, pr: torch.Tensor, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z, _ = ad(c["v_sp"][idx].to(device), c["v_fr"][idx].to(device))
        l = (z @ F.normalize(pr, p=2, dim=1).T) * 10.0
        return z.cpu().numpy(), l.cpu().numpy()

    # M3 FSCIL (3 base -> 1 novel class, 5 episodes)
    base_cls, novel_cls = [0, 1, 2], [3]
    b_idx = np.where(np.isin(y_np, base_cls))[0]
    n_idx = np.where(np.isin(y_np, novel_cls))[0]
    sss_b = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    btr_r, bte_r = next(sss_b.split(np.arange(len(b_idx)), y_np[b_idx]))
    b_tr, b_te = b_idx[btr_r], b_idx[bte_r]
    ad_b_m2, _ = train_vf_or_base_adapter(c["v_sp"][b_tr], c["v_fr"][b_tr], c["y_t"][b_tr], 3, seed=42, device=device, epochs=35, lambda_vf=0.0)
    ad_b_m3, _ = train_vf_or_base_adapter(c["v_sp"][b_tr], c["v_fr"][b_tr], c["y_t"][b_tr], 3, seed=42, device=device, epochs=35, lambda_vf=0.5, sigma_min=0.08)
    with torch.no_grad():
        zb_tr_m2 = ad_b_m2(c["v_sp"][b_tr], c["v_fr"][b_tr])[0].numpy()
        zb_te_m2 = ad_b_m2(c["v_sp"][b_te], c["v_fr"][b_te])[0].numpy()
        zn_m2 = ad_b_m2(c["v_sp"][n_idx], c["v_fr"][n_idx])[0].numpy()
        zb_tr_m3 = ad_b_m3(c["v_sp"][b_tr], c["v_fr"][b_tr])[0].numpy()
        zb_te_m3 = ad_b_m3(c["v_sp"][b_te], c["v_fr"][b_te])[0].numpy()
        zn_m3 = ad_b_m3(c["v_sp"][n_idx], c["v_fr"][n_idx])[0].numpy()

    ub_tr_d = build_dual_subspace_features(zb_tr_m3, c["raw_cat"][b_tr], beta=0.35)
    ub_te_d = build_dual_subspace_features(zb_te_m3, c["raw_cat"][b_te], beta=0.35)
    un_d = build_dual_subspace_features(zn_m3, c["raw_cat"][n_idx], beta=0.35)

    methods_m3 = ["Naive_FineTune", "Frozen_Prototype_Mean", "M2_Collapsed_Analytic", "M3_PreAdapter_Balanced", "M3_DualSubspace_VF_Balanced"]
    m3_fscil: Dict[str, Any] = {}
    for k_shot in [1, 5, 10]:
        ep_res: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods_m3}
        lats: List[float] = []
        for ep in range(5):
            rng = np.random.default_rng(900 + 23 * ep + k_shot)
            pos = np.where(y_np[n_idx] == 3)[0]
            sup = rng.choice(pos, size=k_shot, replace=False)
            qry = np.setdiff1d(pos, sup)
            y_sup, y_qry = y_np[n_idx][sup], y_np[n_idx][qry]

            m2_acl = AnalyticContinualLearner(zb_tr_m2.shape[1], proj_dim=1024, ridge_lambda=10.0, seed=42 + ep).fit_base(zb_tr_m2, y_np[b_tr])
            bb = float((m2_acl.predict(zb_te_m2) == y_np[b_te]).mean())
            m2_acl.increment_classes(zn_m2[sup], y_sup)
            ep_res["M2_Collapsed_Analytic"].append(compute_continual_metrics(bb, float((m2_acl.predict(zb_te_m2) == y_np[b_te]).mean()), float((m2_acl.predict(zn_m2[qry]) == y_qry).mean())))

            m3_pre = DualSubspaceBalancedAnalyticLearner(c["raw_cat"].shape[1], proj_dim=1024, ridge_lambda=1.0, beta_etf=0.0, alpha_proto=0.35, seed=42 + ep).fit_base(c["raw_cat"][b_tr], y_np[b_tr])
            bb = float((m3_pre.predict(c["raw_cat"][b_te]) == y_np[b_te]).mean())
            m3_pre.increment_classes(c["raw_cat"][n_idx][sup], y_sup)
            ep_res["M3_PreAdapter_Balanced"].append(compute_continual_metrics(bb, float((m3_pre.predict(c["raw_cat"][b_te]) == y_np[b_te]).mean()), float((m3_pre.predict(c["raw_cat"][n_idx][qry]) == y_qry).mean())))

            m3_dual = DualSubspaceBalancedAnalyticLearner(ub_tr_d.shape[1], proj_dim=1024, ridge_lambda=1.0, beta_etf=0.35, alpha_proto=0.35, seed=42 + ep).fit_base(ub_tr_d, y_np[b_tr])
            bb = float((m3_dual.predict(ub_te_d) == y_np[b_te]).mean())
            tu = time.perf_counter()
            m3_dual.increment_classes(un_d[sup], y_sup)
            lats.append((time.perf_counter() - tu) * 1000.0)
            ep_res["M3_DualSubspace_VF_Balanced"].append(compute_continual_metrics(bb, float((m3_dual.predict(ub_te_d) == y_np[b_te]).mean()), float((m3_dual.predict(un_d[qry]) == y_qry).mean())))

            pm_tr = {cl: ub_tr_d[y_np[b_tr] == cl] for cl in base_cls}
            bb = float((predict_frozen_prototype_mean(pm_tr, ub_te_d) == y_np[b_te]).mean())
            pm_inc = dict(pm_tr); pm_inc[3] = un_d[sup]
            ep_res["Frozen_Prototype_Mean"].append(compute_continual_metrics(bb, float((predict_frozen_prototype_mean(pm_inc, ub_te_d) == y_np[b_te]).mean()), float((predict_frozen_prototype_mean(pm_inc, un_d[qry]) == y_qry).mean())))

            torch.manual_seed(42 + ep)
            clf = nn.Linear(zb_tr_m2.shape[1], 4)
            opt_ft = torch.optim.Adam(clf.parameters(), lr=1e-2)
            zbt, ybt = torch.from_numpy(zb_tr_m2).float(), torch.from_numpy(y_np[b_tr]).long()
            for _ in range(25):
                loss = F.cross_entropy(clf(zbt), ybt); opt_ft.zero_grad(); loss.backward(); opt_ft.step()
            with torch.no_grad():
                bb = float((clf(torch.from_numpy(zb_te_m2).float()).argmax(1).numpy() == y_np[b_te]).mean())
            znt, ynt = torch.from_numpy(zn_m2[sup]).float(), torch.from_numpy(y_sup).long()
            for _ in range(30):
                loss = F.cross_entropy(clf(znt), ynt); opt_ft.zero_grad(); loss.backward(); opt_ft.step()
            with torch.no_grad():
                ep_res["Naive_FineTune"].append(compute_continual_metrics(bb, float((clf(torch.from_numpy(zb_te_m2).float()).argmax(1).numpy() == y_np[b_te]).mean()), float((clf(torch.from_numpy(zn_m2[qry]).float()).argmax(1).numpy() == y_qry).mean())))

        m3_fscil[f"{k_shot}-shot"] = {
            m: {k: float(np.mean([r[k] for r in ep_res[m]])) for k in ["base_acc_before", "base_acc_after", "novel_acc_after", "forgetting_rate", "harmonic_mean", "avg_incremental_acc"]}
            for m in methods_m3
        }
        m3_fscil[f"{k_shot}-shot"]["M3_DualSubspace_VF_Balanced"]["update_latency_ms"] = float(np.mean(lats))

    # M4 4-way Leave-One-Class-Out Open-Set (uses all 400 patch tokens!)
    patch_iso = _compute_patch_iso(c, tr_idx, device)
    assert patch_iso is not None
    os_methods = ["MSP", "Energy", "M2_Mahalanobis_EVT", "ViM_Only", "Patch_Isolation_Only", "M4_ViM_Patch_Energy"]
    os_acc: Dict[str, List[Dict[str, float]]] = {m: [] for m in os_methods}
    for p_idx, (known_cls, unk_cls) in enumerate(build_openset_partitions(num_c)):
        k_mask = np.isin(y_np, known_cls)
        u_mask = np.isin(y_np, unk_cls)
        k_map = {cl: i for i, cl in enumerate(known_cls)}
        yk = np.asarray([k_map[cl] for cl in y_np[k_mask]], dtype=np.int64)
        k_idx, u_idx = np.where(k_mask)[0], np.where(u_mask)[0]
        s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=400 + p_idx)
        s_tr, s_ev = next(s1.split(np.arange(len(yk)), yk))
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=500 + p_idx)
        s_ca, s_te = next(s2.split(np.arange(len(s_ev)), yk[s_ev]))
        i_tr, i_ca, i_te = k_idx[s_tr], k_idx[s_ev[s_ca]], k_idx[s_ev[s_te]]
        ad_os, pr_os = train_vf_or_base_adapter(c["v_sp"][i_tr], c["v_fr"][i_tr], torch.tensor(yk[s_tr], dtype=torch.long), len(known_cls), seed=42 + p_idx, device=device, epochs=35, lambda_vf=0.5)
        ztr, ltr = _emb_log(ad_os, pr_os, i_tr)
        zca, lca = _emb_log(ad_os, pr_os, i_ca)
        zte, lte = _emb_log(ad_os, pr_os, i_te)
        zu, lu = _emb_log(ad_os, pr_os, u_idx)
        dm2 = OpenSetDetector(mahalanobis_weight=0.65).fit(ztr, yk[s_tr], logits=ltr, cal_embeddings=zca, cal_logits=lca)
        sk2, su2 = dm2.score(zte, lte), dm2.score(zu, lu)
        dm4 = ViMPatchOpenSetDetector(w_vim=0.45, w_energy=0.35, w_patch=0.20).fit(c["raw_cat"][i_tr], c["raw_cat"][i_ca], lca, patch_scores_cal=patch_iso[i_ca])
        sk4, su4 = dm4.score(c["raw_cat"][i_te], lte, patch_scores=patch_iso[i_te]), dm4.score(c["raw_cat"][u_idx], lu, patch_scores=patch_iso[u_idx])
        ypk = lte.argmax(axis=1)
        for mn, (sk, su) in {
            "MSP": (sk2["msp_ood"], su2["msp_ood"]),
            "Energy": (sk4["energy"], su4["energy"]),
            "M2_Mahalanobis_EVT": (sk2["combined_ood_score"], su2["combined_ood_score"]),
            "ViM_Only": (sk4["vim_residual"], su4["vim_residual"]),
            "Patch_Isolation_Only": (sk4["patch_isolation"], su4["patch_isolation"]),
            "M4_ViM_Patch_Energy": (sk4["combined_vim_score"], su4["combined_vim_score"]),
        }.items():
            os_acc[mn].append(compute_openset_metrics(yk[s_ev[s_te]], ypk, sk, su))
    m4_openset = {m: {k: float(np.mean([r[k] for r in os_acc[m]])) for k in ["auroc", "aupr_out", "fpr_at_95tpr", "oscr", "h_score"]} for m in os_methods}

    # M6 Disjoint val_adj / cal_cp Logit Adjustment & Mondrian Conformal Triage
    _, l_val_adj = _emb_log(ad_m3, pr_m3, val_adj_idx)
    _, l_cal_cp = _emb_log(ad_m3, pr_m3, cal_cp_idx)
    _, l_te = _emb_log(ad_m3, pr_m3, te_idx)
    tr_counts = [max(int((y_np[tr_idx] == cl).sum()), 1) for cl in range(num_c)]
    adj = PostHocLogitAdjuster().fit(l_val_adj, y_np[val_adj_idx], train_class_counts=tr_counts)
    p_un = _softmax_np(l_te, scale=1.0)
    p_tm = adj.transform(l_te, use_prior_adj=False)
    p_aj = adj.transform(l_te, use_prior_adj=True)
    p_cp = adj.transform(l_cal_cp, use_prior_adj=True)
    mu = compute_classification_metrics(y_np[te_idx], p_un.argmax(1), y_prob=p_un, minority_classes=minority)
    mt = compute_classification_metrics(y_np[te_idx], p_tm.argmax(1), y_prob=p_tm, minority_classes=minority)
    ma = compute_classification_metrics(y_np[te_idx], p_aj.argmax(1), y_prob=p_aj, minority_classes=minority)
    sweep = []
    for alpha in (0.05, 0.10, 0.15, 0.20):
        cm_g = MondrianConformalTriage(alpha=alpha, mondrian=False, normal_class_idx=None).fit(p_cp, y_np[cal_cp_idx])
        cm_m = MondrianConformalTriage(alpha=alpha, mondrian=True, normal_class_idx=None).fit(p_cp, y_np[cal_cp_idx])
        sweep.append({"alpha": alpha, "target_coverage": round(1.0 - alpha, 2), "marginal": cm_g.evaluate(p_aj, y_np[te_idx]), "mondrian": cm_m.evaluate(p_aj, y_np[te_idx])})
    m6_sum = {
        "n_val_adj": int(len(val_adj_idx)),
        "n_cal_cp": int(len(cal_cp_idx)),
        "fitted_temperature": round(adj.temperature_, 4),
        "fitted_prior_gamma": round(adj.gamma_, 4),
        "uncalibrated": {"macro_f1": float(mu["macro_f1"]), "minority_f1": float(mu["minority_f1"]), "ece": float(mu["ece"])},
        "temp_scaled": {"macro_f1": float(mt["macro_f1"]), "minority_f1": float(mt["minority_f1"]), "ece": float(mt["ece"])},
        "logit_adjusted": {"macro_f1": float(ma["macro_f1"]), "minority_f1": float(ma["minority_f1"]), "ece": float(ma["ece"])},
        "conformal_sweep": sweep,
    }

    report = {
        "mode": "gpu_full_from_cache",
        "is_synthetic_cpu_smoke": False,
        "computed_from_real_gpu_cache": True,
        "dataset": {"dataset": "tilda", "is_synthetic_cpu_smoke": False, "class_names": names, "class_counts": c["counts"], "n": c["n"]},
        "backbone": "dinov2_vits14",
        "device": "cpu_from_gpu_fp16_cache",
        "epochs": 35,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "m3_plasticity_fscil": m3_fscil,
        "m4_openset": m4_openset,
        "m4_xai_bbox": {},
        "m5_degradation_tta": {},
        "m5_note": "M5 requires raw RGB images (not stored in FP16 embedding cache).",
        "m6_logit_adj_and_conformal": m6_sum,
    }
    out_j = RESULTS_DIR / "m36_summary_tilda_dinov2.json"
    out_c = RESULTS_DIR / "m36_tables_tilda_dinov2.csv"
    out_j.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows: List[Dict[str, Any]] = []
    for sh, md in m3_fscil.items():
        for m, v in md.items():
            rows.append({"milestone": "M3_FSCIL", "setting": sh, "method": m, "primary": round(v["harmonic_mean"], 4), "secondary": round(v["novel_acc_after"], 4), "tertiary": round(v["forgetting_rate"], 4)})
    for m, v in m4_openset.items():
        rows.append({"milestone": "M4_OpenSet", "setting": "4way_loco", "method": m, "primary": round(v["auroc"], 4), "secondary": round(v["oscr"], 4), "tertiary": round(v["fpr_at_95tpr"], 4)})
    for r in sweep:
        for kd in ("marginal", "mondrian"):
            ev = r[kd]
            rows.append({"milestone": "M6_Conformal", "setting": f"alpha={r['alpha']}", "method": kd, "primary": round(ev["worst_class_coverage"], 4), "secondary": round(ev["auto_resolved_rate"], 4), "tertiary": round(ev["auto_error_rate"], 4)})
    with out_c.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print(f"  TILDA 5-shot HM : { {k: round(v['harmonic_mean'],3) for k,v in m3_fscil['5-shot'].items()} }")
    print(f"  TILDA 4-way OSR : { {k: round(v['auroc'],3) for k,v in m4_openset.items()} }")
    print(f"  TILDA M6 a=0.10 : Marg w={sweep[1]['marginal']['worst_class_coverage']:.3f} auto={sweep[1]['marginal']['auto_resolved_rate']:.3f} | Mond w={sweep[1]['mondrian']['worst_class_coverage']:.3f} auto={sweep[1]['mondrian']['auto_resolved_rate']:.3f} vac={sweep[1]['mondrian']['vacuous_classes']}")
    print(f"  Saved -> {out_j} ({report['runtime_sec']:.1f}s)")
    return report


def run_multiseed_audit(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n=== [Part B] 5-Seed Rigorous Statistical Audit Across ALL 4 Real-GPU Caches ===")
    seeds = [42, 43, 44, 45, 46]
    caches = {
        "chenab_dinov2": _load_cache(RESULTS_DIR / "feature_cache_chenab_dinov2_vits14.npz"),
        "chenab_resnet50": _load_cache(RESULTS_DIR / "feature_cache_chenab_resnet50.npz"),
        "aitex_dinov2": _load_cache(RESULTS_DIR / "feature_cache_aitex_dinov2_vits14.npz"),
        "tilda_dinov2": _load_cache(RESULTS_DIR / "feature_cache_tilda_dinov2_vits14.npz"),
    }

    p_family: Dict[str, float] = {}
    audit_m3: Dict[str, Any] = {}
    audit_m6: Dict[str, Any] = {}
    audit_m4: Dict[str, Any] = {}

    for tag, c in caches.items():
        y_np, num_c = c["y_np"], c["num_classes"]
        base_cls = [0, 1, 2, 3, 4] if num_c >= 7 else list(range(num_c - 1))
        novel_cls = [cl for cl in range(num_c) if cl not in base_cls]
        b_idx = np.where(np.isin(y_np, base_cls))[0]
        n_idx = np.where(np.isin(y_np, novel_cls))[0]

        # --- M3 FSCIL (5 splits x 3 episodes = 15 paired runs) ---
        nov_m3, nov_m2, hm_m3, hm_m2, fg_m3, fg_m2 = {5: [], 10: []}, {5: [], 10: []}, {5: [], 10: []}, {5: [], 10: []}, {5: [], 10: []}, {5: [], 10: []}
        for s in seeds:
            sss_b = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=s)
            btr_r, bte_r = next(sss_b.split(np.arange(len(b_idx)), y_np[b_idx]))
            b_tr, b_te = b_idx[btr_r], b_idx[bte_r]
            ad2, _ = train_vf_or_base_adapter(c["v_sp"][b_tr], c["v_fr"][b_tr], c["y_t"][b_tr], len(base_cls), seed=s, device=device, epochs=24, lambda_vf=0.0)
            ad3, _ = train_vf_or_base_adapter(c["v_sp"][b_tr], c["v_fr"][b_tr], c["y_t"][b_tr], len(base_cls), seed=s, device=device, epochs=24, lambda_vf=0.5, sigma_min=0.08)
            with torch.no_grad():
                zb2_tr, zb2_te, zn2 = ad2(c["v_sp"][b_tr], c["v_fr"][b_tr])[0].numpy(), ad2(c["v_sp"][b_te], c["v_fr"][b_te])[0].numpy(), ad2(c["v_sp"][n_idx], c["v_fr"][n_idx])[0].numpy()
                zb3_tr, zb3_te, zn3 = ad3(c["v_sp"][b_tr], c["v_fr"][b_tr])[0].numpy(), ad3(c["v_sp"][b_te], c["v_fr"][b_te])[0].numpy(), ad3(c["v_sp"][n_idx], c["v_fr"][n_idx])[0].numpy()
            ud_tr = build_dual_subspace_features(zb3_tr, c["raw_cat"][b_tr], beta=0.35)
            ud_te = build_dual_subspace_features(zb3_te, c["raw_cat"][b_te], beta=0.35)
            ud_n = build_dual_subspace_features(zn3, c["raw_cat"][n_idx], beta=0.35)
            for ks in (5, 10):
                for ep in range(3):
                    rng = np.random.default_rng(2000 + s * 31 + ep * 7 + ks)
                    sup_l, qry_l = [], []
                    for nc in novel_cls:
                        pos = np.where(y_np[n_idx] == nc)[0]
                        ke = min(ks, max(1, len(pos) // 2))
                        ch = rng.choice(pos, size=ke, replace=False)
                        sup_l.append(ch); qry_l.append(np.setdiff1d(pos, ch))
                    sup, qry = np.concatenate(sup_l), np.concatenate(qry_l)
                    a2 = AnalyticContinualLearner(zb2_tr.shape[1], proj_dim=512, ridge_lambda=10.0, seed=s + ep).fit_base(zb2_tr, y_np[b_tr])
                    bb2 = float((a2.predict(zb2_te) == y_np[b_te]).mean())
                    a2.increment_classes(zn2[sup], y_np[n_idx][sup])
                    r2 = compute_continual_metrics(bb2, float((a2.predict(zb2_te) == y_np[b_te]).mean()), float((a2.predict(zn2[qry]) == y_np[n_idx][qry]).mean()))
                    a3 = DualSubspaceBalancedAnalyticLearner(ud_tr.shape[1], proj_dim=512, ridge_lambda=1.0, beta_etf=0.35, alpha_proto=0.35, seed=s + ep).fit_base(ud_tr, y_np[b_tr])
                    bb3 = float((a3.predict(ud_te) == y_np[b_te]).mean())
                    a3.increment_classes(ud_n[sup], y_np[n_idx][sup])
                    r3 = compute_continual_metrics(bb3, float((a3.predict(ud_te) == y_np[b_te]).mean()), float((a3.predict(ud_n[qry]) == y_np[n_idx][qry]).mean()))
                    nov_m2[ks].append(r2["novel_acc_after"]); nov_m3[ks].append(r3["novel_acc_after"])
                    hm_m2[ks].append(r2["harmonic_mean"]); hm_m3[ks].append(r3["harmonic_mean"])
                    fg_m2[ks].append(r2["forgetting_rate"]); fg_m3[ks].append(r3["forgetting_rate"])

        audit_m3[tag] = {}
        for ks in (5, 10):
            st_hm = _paired_stats(hm_m3[ks], hm_m2[ks], seed=42 + ks)
            st_nv = _paired_stats(nov_m3[ks], nov_m2[ks], seed=52 + ks)
            st_fg = _paired_stats(fg_m3[ks], fg_m2[ks], seed=62 + ks)
            p_family[f"M3_HM_{tag}_{ks}s"] = st_hm["p_wilcoxon"]
            audit_m3[tag][f"{ks}-shot"] = {"hm_M3_minus_M2": st_hm, "novel_M3_minus_M2": st_nv, "forgetting_M3_minus_M2": st_fg}
        print(f"  [M3 {tag:15s}] 5s HM {audit_m3[tag]['5-shot']['hm_M3_minus_M2']['mean_b']:.3f}->{audit_m3[tag]['5-shot']['hm_M3_minus_M2']['mean_a']:.3f} (p={audit_m3[tag]['5-shot']['hm_M3_minus_M2']['p_wilcoxon']:.5f}) | 10s HM {audit_m3[tag]['10-shot']['hm_M3_minus_M2']['mean_b']:.3f}->{audit_m3[tag]['10-shot']['hm_M3_minus_M2']['mean_a']:.3f}")

        # --- M6 Disjoint 5-Seed Mondrian vs Marginal Audit ---
        m6_res: Dict[str, Any] = {}
        for alpha in (0.10, 0.15, 0.20):
            wm_g, wm_m, am_g, am_m, er_g, er_m, vacs = [], [], [], [], [], [], []
            for s in seeds:
                s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=s)
                tr_i, ev_i = next(s1.split(np.arange(c["n"]), y_np))
                s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=s + 100)
                ca_r, te_r = next(s2.split(np.arange(len(ev_i)), y_np[ev_i]))
                ca_i, te_i = ev_i[ca_r], ev_i[te_r]
                va_i, cp_i = _safe_half_split(ca_i, y_np, seed=s + 200)
                ad, pr = train_vf_or_base_adapter(c["v_sp"][tr_i], c["v_fr"][tr_i], c["y_t"][tr_i], num_c, seed=s, device=device, epochs=24, lambda_vf=0.5)
                with torch.no_grad():
                    pr_n = F.normalize(pr, p=2, dim=1)
                    lv = (ad(c["v_sp"][va_i], c["v_fr"][va_i])[0] @ pr_n.T * 10.0).numpy()
                    lc = (ad(c["v_sp"][cp_i], c["v_fr"][cp_i])[0] @ pr_n.T * 10.0).numpy()
                    lt = (ad(c["v_sp"][te_i], c["v_fr"][te_i])[0] @ pr_n.T * 10.0).numpy()
                tr_cnt = [max(int((y_np[tr_i] == cl).sum()), 1) for cl in range(num_c)]
                adj = PostHocLogitAdjuster().fit(lv, y_np[va_i], tr_cnt)
                p_cp, p_te = adj.transform(lc, True), adj.transform(lt, True)
                eg = MondrianConformalTriage(alpha=alpha, mondrian=False).fit(p_cp, y_np[cp_i]).evaluate(p_te, y_np[te_i])
                em = MondrianConformalTriage(alpha=alpha, mondrian=True).fit(p_cp, y_np[cp_i]).evaluate(p_te, y_np[te_i])
                wm_g.append(eg["worst_class_coverage"]); wm_m.append(em["worst_class_coverage"])
                am_g.append(eg["auto_resolved_rate"]); am_m.append(em["auto_resolved_rate"])
                er_g.append(eg["auto_error_rate"]); er_m.append(em["auto_error_rate"])
                vacs.append(len(em["vacuous_classes"]))
            st_w = _paired_stats(wm_m, wm_g, seed=int(alpha * 1000))
            p_family[f"M6_WorstCov_{tag}_a{int(alpha*100)}"] = st_w["p_wilcoxon"]
            m6_res[f"alpha={alpha:.2f}"] = {
                "worst_cov_mondrian_minus_marginal": st_w,
                "auto_resolved_mean_marg_vs_mond": [round(float(np.mean(am_g)), 4), round(float(np.mean(am_m)), 4)],
                "auto_err_mean_marg_vs_mond": [round(float(np.mean(er_g)), 4), round(float(np.mean(er_m)), 4)],
                "mean_n_vacuous_classes": round(float(np.mean(vacs)), 2),
            }
        audit_m6[tag] = m6_res
        print(f"  [M6 {tag:15s}] a=0.10 worst_cov {m6_res['alpha=0.10']['worst_cov_mondrian_minus_marginal']['mean_b']:.3f}->{m6_res['alpha=0.10']['worst_cov_mondrian_minus_marginal']['mean_a']:.3f} (auto={m6_res['alpha=0.10']['auto_resolved_mean_marg_vs_mond'][1]:.3f}, vac={m6_res['alpha=0.10']['mean_n_vacuous_classes']})")

        # --- M4 Open-Set (partitions x 3 seeds, pre-adapter ViM+Energy vs M2 Mahalanobis+EVT) ---
        parts = build_openset_partitions(num_c)
        au_m4, au_m2, au_en, fp_m4, fp_m2 = [], [], [], [], []
        for p_idx, (kcls, ucls) in enumerate(parts):
            km, um = np.isin(y_np, kcls), np.isin(y_np, ucls)
            kmap = {cl: i for i, cl in enumerate(kcls)}
            yk = np.asarray([kmap[cl] for cl in y_np[km]], dtype=np.int64)
            ki, ui = np.where(km)[0], np.where(um)[0]
            if len(ui) < 2 or min(int((yk == cl).sum()) for cl in np.unique(yk)) < 4:
                continue
            for sd in (42, 43, 44):
                s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=400 + p_idx * 10 + sd)
                str_, sev = next(s1.split(np.arange(len(yk)), yk))
                s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=500 + p_idx * 10 + sd)
                sca, ste = next(s2.split(np.arange(len(sev)), yk[sev]))
                itr, ica, ite = ki[str_], ki[sev[sca]], ki[sev[ste]]
                ad_o, pr_o = train_vf_or_base_adapter(c["v_sp"][itr], c["v_fr"][itr], torch.tensor(yk[str_], dtype=torch.long), len(kcls), seed=sd + p_idx, device=device, epochs=24, lambda_vf=0.5)
                with torch.no_grad():
                    pn = F.normalize(pr_o, p=2, dim=1)
                    ztr, ltr = ad_o(c["v_sp"][itr], c["v_fr"][itr])[0].numpy(), (ad_o(c["v_sp"][itr], c["v_fr"][itr])[0] @ pn.T * 10.0).numpy()
                    zca, lca = ad_o(c["v_sp"][ica], c["v_fr"][ica])[0].numpy(), (ad_o(c["v_sp"][ica], c["v_fr"][ica])[0] @ pn.T * 10.0).numpy()
                    zte, lte = ad_o(c["v_sp"][ite], c["v_fr"][ite])[0].numpy(), (ad_o(c["v_sp"][ite], c["v_fr"][ite])[0] @ pn.T * 10.0).numpy()
                    zu, lu = ad_o(c["v_sp"][ui], c["v_fr"][ui])[0].numpy(), (ad_o(c["v_sp"][ui], c["v_fr"][ui])[0] @ pn.T * 10.0).numpy()
                dm2 = OpenSetDetector(mahalanobis_weight=0.65).fit(ztr, yk[str_], logits=ltr, cal_embeddings=zca, cal_logits=lca)
                sk2, su2 = dm2.score(zte, lte), dm2.score(zu, lu)
                dm4 = ViMPatchOpenSetDetector(w_vim=0.55, w_energy=0.45, w_patch=0.0).fit(c["raw_cat"][itr], c["raw_cat"][ica], lca, patch_scores_cal=None)
                sk4, su4 = dm4.score(c["raw_cat"][ite], lte), dm4.score(c["raw_cat"][ui], lu)
                om2 = compute_openset_metrics(yk[sev[ste]], lte.argmax(1), sk2["combined_ood_score"], su2["combined_ood_score"])
                om4 = compute_openset_metrics(yk[sev[ste]], lte.argmax(1), sk4["combined_vim_score"], su4["combined_vim_score"])
                ome = compute_openset_metrics(yk[sev[ste]], lte.argmax(1), sk4["energy"], su4["energy"])
                au_m2.append(om2["auroc"]); au_m4.append(om4["auroc"]); au_en.append(ome["auroc"])
                fp_m2.append(om2["fpr_at_95tpr"]); fp_m4.append(om4["fpr_at_95tpr"])
        st_o = _paired_stats(au_m4, au_m2, seed=77)
        p_family[f"M4_AUROC_{tag}"] = st_o["p_wilcoxon"]
        audit_m4[tag] = {
            "n_folds": len(au_m4),
            "note": "ViM+Energy (no patch scores, since caches store <=512 patch tokens for Chenab/AITEX).",
            "auroc_M4_ViMEnergy_minus_M2_MahalEVT": st_o,
            "auroc_energy_mean": round(float(np.mean(au_en)), 5),
            "fpr95_M2_vs_M4_mean": [round(float(np.mean(fp_m2)), 5), round(float(np.mean(fp_m4)), 5)],
        }
        print(f"  [M4 {tag:15s}] ({len(au_m4)}f) AUROC M2={st_o['mean_b']:.4f} vs ViM+Eng={st_o['mean_a']:.4f} (p={st_o['p_wilcoxon']:.5f})")

    # --- M3 Cross-Domain Transfer (DINOv2-S: Chenab->TILDA and Chenab->AITEX, 15 paired splits!) ---
    audit_cd: Dict[str, Any] = {}
    src = caches["chenab_dinov2"]
    ad_src, _ = train_vf_or_base_adapter(src["v_sp"], src["v_fr"], src["y_t"], src["num_classes"], seed=42, device=device, epochs=24, lambda_vf=0.5, sigma_min=0.08)
    for tgt_key in ("tilda_dinov2", "aitex_dinov2"):
        tgt = caches[tgt_key]
        with torch.no_grad():
            tz = ad_src(tgt["v_sp"], tgt["v_fr"])[0].numpy()
        t_dual = build_dual_subspace_features(tz, tgt["raw_cat"], beta=0.25)
        ty = tgt["y_np"]
        cd_entry: Dict[str, Any] = {}
        for ks in (5, 10, 20):
            f_pre, f_dual = [], []
            for s in range(15):
                rng = np.random.default_rng(1200 + 29 * s + ks)
                sp_l, qr_l = [], []
                for cl in range(tgt["num_classes"]):
                    pos = np.where(ty == cl)[0]
                    ke = min(ks, max(1, len(pos) // 2))
                    ch = rng.choice(pos, size=ke, replace=False)
                    sp_l.append(ch); qr_l.append(np.setdiff1d(pos, ch))
                sup, qry = np.concatenate(sp_l), np.concatenate(qr_l)
                c_pre = DualSubspaceBalancedAnalyticLearner(tgt["raw_cat"].shape[1], proj_dim=512, ridge_lambda=1.0, alpha_proto=0.35, seed=42 + s).fit_base(tgt["raw_cat"][sup], ty[sup])
                c_du = DualSubspaceBalancedAnalyticLearner(t_dual.shape[1], proj_dim=512, ridge_lambda=1.0, alpha_proto=0.35, seed=42 + s).fit_base(t_dual[sup], ty[sup])
                f_pre.append(float(compute_classification_metrics(ty[qry], c_pre.predict(tgt["raw_cat"][qry]))["macro_f1"]))
                f_dual.append(float(compute_classification_metrics(ty[qry], c_du.predict(t_dual[qry]))["macro_f1"]))
            st_cd = _paired_stats(f_pre, f_dual, seed=300 + ks)
            p_family[f"CD_Pre_vs_Dual_{tgt_key}_{ks}s"] = st_cd["p_wilcoxon"]
            cd_entry[f"{ks}-shot"] = {"pre_adapter_minus_dual_f1": st_cd}
        audit_cd[f"chenab_to_{tgt_key}"] = cd_entry
        print(f"  [CD chenab->{tgt_key:12s}] 20s Pre={cd_entry['20-shot']['pre_adapter_minus_dual_f1']['mean_a']:.4f} vs Dual={cd_entry['20-shot']['pre_adapter_minus_dual_f1']['mean_b']:.4f} (p={cd_entry['20-shot']['pre_adapter_minus_dual_f1']['p_wilcoxon']:.5f})")

    keys_f = list(p_family.keys())
    try:
        vals_f = holm_bonferroni([p_family[k] for k in keys_f])
        holm_map = {k: round(float(v), 6) for k, v in zip(keys_f, vals_f)}
    except Exception:
        holm_map = holm_bonferroni(p_family)  # type: ignore[arg-type]

    out = {
        "is_synthetic_cpu_smoke": False,
        "computed_from_real_gpu_cache": True,
        "seeds": seeds,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "m3_fscil_5seed_15ep": audit_m3,
        "m3_cross_domain_15split": audit_cd,
        "m4_openset_multiseed": audit_m4,
        "m6_mondrian_vs_marginal_5seed": audit_m6,
        "family_p_wilcoxon_raw": {k: round(float(v), 6) for k, v in p_family.items()},
        "family_p_wilcoxon_holm": holm_map,
    }
    out_p = RESULTS_DIR / "m36_multiseed_audit_real_gpu_caches.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved 5-seed statistical audit -> {out_p} ({out['runtime_sec']:.1f}s)")
    return out


def main() -> None:
    device = torch.device("cpu")
    run_tilda_completion(device)
    run_multiseed_audit(device)


if __name__ == "__main__":
    main()
