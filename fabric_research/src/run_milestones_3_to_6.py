"""Unified runner for FreqProto-OW Milestones 3, 4, 5, and 6.

Directly solves all 4 measured failure modes from Milestone 2:
  M3: Variability-Floor ETF + Dual-Subspace Class-Balanced Gram FSCIL & Cross-Domain
  M4: CAD-Free Self-MuSc / AnomalyDINO Patch XAI + ViM Subspace Open-Set
  M5: Fast Physics-Guided Spectral Restoration + Non-Destructive LayerNorm/Gate TTA
  M6: Post-Hoc Logit Adjustment + Mondrian Conformal 3-Way Factory QA Triage

Also supports `--save-cache` to dump compact FP16 frozen embeddings & patch tokens
so unlimited follow-up experiments run in seconds on local CPU.
"""

from __future__ import annotations

import argparse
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
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cross_domain_and_simclr import discover_dataset_dir
from src.datasets_registry import (
    apply_factory_degradation,
    create_synthetic_textile_benchmark,
    load_dataset_with_metadata,
)
from src.etf_prototypes import AdaptiveTempETFLoss, generate_simplex_etf
from src.frequency_features import RadialSpectralExtractor
from src.m3_plasticity_fscil import (
    DualSubspaceBalancedAnalyticLearner,
    VariabilityFloorETFLoss,
    build_dual_subspace_features,
)
from src.m4_selfmusc_vim_openset import SelfMuScLocalizer, ViMPatchOpenSetDetector
from src.m5_restoration_tta import PhysicsSpectralRestorer, adapt_and_predict_tta
from src.m6_conformal_triage import MondrianConformalTriage, PostHocLogitAdjuster
from src.metrics_utils import (
    cohens_d,
    compute_classification_metrics,
    compute_continual_metrics,
    compute_openset_metrics,
    compute_xai_bbox_metrics,
    holm_bonferroni,
    nadeau_bengio_ttest,
)
from src.model_freqproto import BackboneWrapper, CrossGatedFusionAdapter, FreqProtoOWModel
from src.openset_continual import (
    AnalyticContinualLearner,
    OpenSetDetector,
    predict_frozen_prototype_mean,
)
from src.run_experiments import load_real_images_to_tensor, set_seed


@torch.no_grad()
def extract_full_cache(
    backbone: BackboneWrapper,
    freq_ext: RadialSpectralExtractor,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
    keep_patch_tokens: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Tuple[int, int]]:
    backbone.eval().to(device)
    freq_ext.eval().to(device)
    vs_list, vf_list, pt_list = [], [], []
    grid = (1, 1)
    for i in range(0, len(images), batch_size):
        bx = images[i : i + batch_size].to(device)
        vs, pt, g = backbone.forward_features(bx)
        vf = freq_ext(bx)
        grid = g
        vs_list.append(vs.cpu())
        vf_list.append(vf.cpu())
        if keep_patch_tokens:
            pt_list.append(pt.half().cpu())
    v_sp = torch.cat(vs_list, dim=0)
    v_fr = torch.cat(vf_list, dim=0)
    pt_all = torch.cat(pt_list, dim=0) if keep_patch_tokens else None
    return v_sp, v_fr, pt_all, grid


def train_vf_or_base_adapter(
    vs_tr: torch.Tensor,
    vf_tr: torch.Tensor,
    y_tr: torch.Tensor,
    num_classes: int,
    seed: int,
    device: torch.device,
    epochs: int = 18,
    embed_dim: int = 128,
    lambda_vf: float = 0.5,
    sigma_min: float = 0.08,
    lr: float = 3e-3,
    batch_size: int = 32,
) -> Tuple[CrossGatedFusionAdapter, torch.Tensor]:
    set_seed(seed)
    counts = [max(int((y_tr == c).sum().item()), 1) for c in range(num_classes)]
    adapter = CrossGatedFusionAdapter(
        spatial_dim=vs_tr.shape[1],
        freq_dim=vf_tr.shape[1],
        embed_dim=embed_dim,
        dropout=0.15,
        mode="dual",
    ).to(device)
    protos = generate_simplex_etf(num_classes=num_classes, feat_dim=embed_dim, seed=seed).to(device)

    if lambda_vf > 0.0:
        criterion: nn.Module = VariabilityFloorETFLoss(
            class_counts=counts, tau0=0.10, alpha=0.25, margin=0.10,
            lambda_align=0.25, lambda_vf=lambda_vf, sigma_min=sigma_min,
        ).to(device)
    else:
        criterion = AdaptiveTempETFLoss(
            class_counts=counts, tau0=0.10, alpha=0.25, margin=0.10, lambda_align=0.25,
        ).to(device)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loader = DataLoader(TensorDataset(vs_tr, vf_tr, y_tr), batch_size=min(batch_size, len(y_tr)), shuffle=True)

    adapter.train()
    for _ in range(epochs):
        for bs, bf, by in loader:
            bs, bf, by = bs.to(device), bf.to(device), by.to(device)
            z, _ = adapter(bs, bf)
            loss = criterion(z, by, protos)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    adapter.eval()
    return adapter, protos


def _load_any_dataset(
    key: str,
    backbone_name: str,
    data_dir: Optional[Path] = None,
    is_target: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Optional[List[List[Tuple[int, float, float, float, float]]]], Dict[str, Any], bool]:
    if key.startswith("synthetic"):
        counts = [60, 50, 45, 40, 35, 35, 35] if is_target else [140, 65, 55, 50, 45, 28, 25]
        imgs, labels, names, meta = create_synthetic_textile_benchmark(seed=seed + (100 if is_target else 0), img_size=64, class_counts=counts)
        if is_target:
            imgs = apply_factory_degradation(imgs, mode="low_light", gamma=0.55, noise_std=0.025, seed=seed)
            meta["dataset"] = "synthetic_target_shifted_domain"
        return imgs, labels, names, None, meta, True

    resolved = data_dir if data_dir is not None else discover_dataset_dir(key)
    if resolved is None:
        raise FileNotFoundError(f"Could not locate dataset '{key}'.")
    paths, raw_labels, names, bboxes, ds_meta = load_dataset_with_metadata(resolved)
    img_sz = 224 if backbone_name != "cpu_tiny" else 64
    imgs, labels = load_real_images_to_tensor(paths, raw_labels, img_size=img_sz)
    meta = {
        "dataset": key,
        "format": ds_meta.get("format", "unknown"),
        "is_synthetic_cpu_smoke": False,
        "img_size": img_sz,
        "class_names": names,
        "class_counts": ds_meta.get("class_counts", [int((labels == c).sum().item()) for c in range(len(names))]),
    }
    return imgs, labels, names, bboxes, meta, False


def build_openset_partitions(num_classes: int) -> List[Tuple[List[int], List[int]]]:
    """Return valid (known_classes, unknown_classes) 2-tuple partitions for any C >= 3."""
    if num_classes >= 7:
        return [
            ([0, 1, 2, 3, 4], [5, 6]),
            ([0, 1, 2, 5, 6], [3, 4]),
            ([0, 2, 3, 4, 5], [1, 6]),
        ]
    if num_classes >= 3:
        return [([c for c in range(num_classes) if c != u], [u]) for u in range(num_classes)]
    return []


def _softmax_np(scores: np.ndarray, scale: float = 10.0) -> np.ndarray:
    s = scores * scale
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _safe_half_split(indices: np.ndarray, y_all: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split `indices` 50/50 stratified when every present class has >=2 samples, else ShuffleSplit."""
    y_sub = y_all[indices]
    _, cnts = np.unique(y_sub, return_counts=True)
    if len(cnts) >= 2 and int(cnts.min()) >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=int(seed))
        r1, r2 = next(sss.split(np.arange(len(indices)), y_sub))
    else:
        ss = ShuffleSplit(n_splits=1, test_size=0.50, random_state=int(seed))
        r1, r2 = next(ss.split(np.arange(len(indices))))
    return indices[r1], indices[r2]


def run_milestones_3_to_6(
    mode: str,
    dataset_name: str,
    target_name: Optional[str],
    backbone_name: str,
    seeds: Sequence[int],
    epochs: int,
    device_str: str,
    data_dir: Optional[Path] = None,
    save_cache: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))

    images, labels, class_names, bboxes_all, data_meta, is_syn = _load_any_dataset(
        dataset_name, backbone_name, data_dir=data_dir, is_target=False, seed=42
    )
    y_np = labels.numpy()
    num_classes = len(class_names)
    minority_classes = sorted(range(num_classes), key=lambda c: int((labels == c).sum().item()))[:2]
    normal_idx = class_names.index("normal") if "normal" in class_names else None

    backbone = BackboneWrapper(name=backbone_name, pretrained=(backbone_name != "cpu_tiny"), freeze=True, seed=42)
    freq_ext = RadialSpectralExtractor(num_radial_bins=16, num_angle_bins=8)

    print(f"[M3-M6/{mode}] Dataset={data_meta['dataset']} n={len(labels)} C={num_classes} backbone={backbone_name} device={device}")
    v_sp_all, v_fr_all, pt_all, patch_grid = extract_full_cache(backbone, freq_ext, images, device=device, keep_patch_tokens=True)
    assert pt_all is not None
    raw_cat_all = F.normalize(torch.cat([v_sp_all.float(), v_fr_all.float()], dim=1), p=2, dim=1).numpy()

    if save_cache:
        cache_path = ROOT / "results" / f"feature_cache_{data_meta['dataset']}_{backbone_name}.npz"
        keep_n = min(len(images), 512)
        np.savez_compressed(
            cache_path,
            v_spatial=v_sp_all.half().numpy(),
            v_freq=v_fr_all.half().numpy(),
            labels=y_np,
            class_names=np.array(class_names),
            patch_tokens_sub=pt_all[:keep_n].numpy(),
            patch_grid=np.array(patch_grid),
        )
        print(f"  Saved compact FP16 feature cache -> {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB)")

    # Standard 60/20/20 train/cal/test split, then split cal into STRICTLY DISJOINT val_adj / cal_cp
    # (PostHocLogitAdjuster sees ONLY val_adj_idx; MondrianConformalTriage sees ONLY cal_cp_idx!)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=int(seeds[0]))
    tr_idx, eval_idx = next(sss1.split(np.arange(len(y_np)), y_np))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=int(seeds[0]) + 100)
    cal_rel, te_rel = next(sss2.split(np.arange(len(eval_idx)), y_np[eval_idx]))
    cal_idx, te_idx = eval_idx[cal_rel], eval_idx[te_rel]
    val_adj_idx, cal_cp_idx = _safe_half_split(cal_idx, y_np, seed=int(seeds[0]) + 200)

    # Train M2 base adapter (lambda_vf=0) vs M3 Variability-Floor adapter (lambda_vf=0.5)
    adapter_m2, protos_m2 = train_vf_or_base_adapter(
        v_sp_all[tr_idx], v_fr_all[tr_idx], labels[tr_idx], num_classes,
        seed=int(seeds[0]), device=device, epochs=epochs, lambda_vf=0.0,
    )
    adapter_m3, protos_m3 = train_vf_or_base_adapter(
        v_sp_all[tr_idx], v_fr_all[tr_idx], labels[tr_idx], num_classes,
        seed=int(seeds[0]), device=device, epochs=epochs, lambda_vf=0.5, sigma_min=0.08,
    )

    @torch.no_grad()
    def _embed_logits(ad: CrossGatedFusionAdapter, pr: torch.Tensor, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z, _ = ad(v_sp_all[idx].to(device), v_fr_all[idx].to(device))
        l = (z @ F.normalize(pr, p=2, dim=1).T) * 10.0
        return z.cpu().numpy(), l.cpu().numpy()

    z_m3_tr, l_m3_tr = _embed_logits(adapter_m3, protos_m3, tr_idx)
    z_m3_val_adj, l_m3_val_adj = _embed_logits(adapter_m3, protos_m3, val_adj_idx)
    z_m3_cal_cp, l_m3_cal_cp = _embed_logits(adapter_m3, protos_m3, cal_cp_idx)
    z_m3_te, l_m3_te = _embed_logits(adapter_m3, protos_m3, te_idx)

    # ==================================================================
    # MILESTONE 3: Solving Neural Collapse Stability-Plasticity Paradox
    # ==================================================================
    m3_fscil: Dict[str, Any] = {}
    base_cls = [0, 1, 2, 3, 4] if num_classes >= 7 else list(range(max(2, num_classes - 1)))
    novel_cls = [c for c in range(num_classes) if c not in base_cls]
    b_idx = np.where(np.isin(y_np, base_cls))[0]
    n_idx = np.where(np.isin(y_np, novel_cls))[0]
    can_fscil = len(novel_cls) >= 1 and len(n_idx) >= 2 and min(int((y_np[b_idx] == c).sum()) for c in base_cls) >= 3

    if can_fscil:
        sss_b = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
        btr_r, bte_r = next(sss_b.split(np.arange(len(b_idx)), y_np[b_idx]))
        b_tr, b_te = b_idx[btr_r], b_idx[bte_r]

        ad_b_m2, _ = train_vf_or_base_adapter(
            v_sp_all[b_tr], v_fr_all[b_tr], labels[b_tr], len(base_cls),
            seed=42, device=device, epochs=epochs, lambda_vf=0.0,
        )
        ad_b_m3, _ = train_vf_or_base_adapter(
            v_sp_all[b_tr], v_fr_all[b_tr], labels[b_tr], len(base_cls),
            seed=42, device=device, epochs=epochs, lambda_vf=0.5, sigma_min=0.08,
        )
        with torch.no_grad():
            zb_tr_m2 = ad_b_m2(v_sp_all[b_tr].to(device), v_fr_all[b_tr].to(device))[0].cpu().numpy()
            zb_te_m2 = ad_b_m2(v_sp_all[b_te].to(device), v_fr_all[b_te].to(device))[0].cpu().numpy()
            zn_m2 = ad_b_m2(v_sp_all[n_idx].to(device), v_fr_all[n_idx].to(device))[0].cpu().numpy()

            zb_tr_m3 = ad_b_m3(v_sp_all[b_tr].to(device), v_fr_all[b_tr].to(device))[0].cpu().numpy()
            zb_te_m3 = ad_b_m3(v_sp_all[b_te].to(device), v_fr_all[b_te].to(device))[0].cpu().numpy()
            zn_m3 = ad_b_m3(v_sp_all[n_idx].to(device), v_fr_all[n_idx].to(device))[0].cpu().numpy()

        # Dual-subspace representations
        ub_tr_pre = raw_cat_all[b_tr]
        ub_te_pre = raw_cat_all[b_te]
        un_pre = raw_cat_all[n_idx]

        ub_tr_dual = build_dual_subspace_features(zb_tr_m3, ub_tr_pre, beta=0.35)
        ub_te_dual = build_dual_subspace_features(zb_te_m3, ub_te_pre, beta=0.35)
        un_dual = build_dual_subspace_features(zn_m3, un_pre, beta=0.35)

        methods_m3 = [
            "Naive_FineTune",
            "Frozen_Prototype_Mean",
            "M2_Collapsed_Analytic",
            "M3_PreAdapter_Balanced",
            "M3_DualSubspace_VF_Balanced",
        ]
        n_eps = 3 if mode == "cpu_smoke" else 5
        for k_shot in [1, 5, 10]:
            ep_res: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods_m3}
            lats: List[float] = []
            for ep in range(n_eps):
                rng = np.random.default_rng(900 + 23 * ep + k_shot)
                sup_p, qry_p = [], []
                for nc in novel_cls:
                    pos = np.where(y_np[n_idx] == nc)[0]
                    ke = min(k_shot, max(1, len(pos) // 2))
                    ch = rng.choice(pos, size=ke, replace=False)
                    sup_p.append(ch)
                    qry_p.append(np.setdiff1d(pos, ch))
                sup, qry = np.concatenate(sup_p), np.concatenate(qry_p)
                y_sup, y_qry = y_np[n_idx][sup], y_np[n_idx][qry]

                # 1. M2 Collapsed Analytic baseline
                m2_acl = AnalyticContinualLearner(zb_tr_m2.shape[1], proj_dim=1024, ridge_lambda=10.0, seed=42 + ep)
                m2_acl.fit_base(zb_tr_m2, y_np[b_tr])
                bb = float((m2_acl.predict(zb_te_m2) == y_np[b_te]).mean())
                m2_acl.increment_classes(zn_m2[sup], y_sup)
                ba = float((m2_acl.predict(zb_te_m2) == y_np[b_te]).mean())
                na = float((m2_acl.predict(zn_m2[qry]) == y_qry).mean())
                ep_res["M2_Collapsed_Analytic"].append(compute_continual_metrics(bb, ba, na))

                # 2. M3 Pre-Adapter Class-Balanced Gram Analytic (beta=0.0)
                m3_pre = DualSubspaceBalancedAnalyticLearner(ub_tr_pre.shape[1], proj_dim=1024, ridge_lambda=1.0, beta_etf=0.0, alpha_proto=0.35, seed=42 + ep)
                m3_pre.fit_base(ub_tr_pre, y_np[b_tr])
                bb = float((m3_pre.predict(ub_te_pre) == y_np[b_te]).mean())
                m3_pre.increment_classes(un_pre[sup], y_sup)
                ba = float((m3_pre.predict(ub_te_pre) == y_np[b_te]).mean())
                na = float((m3_pre.predict(un_pre[qry]) == y_qry).mean())
                ep_res["M3_PreAdapter_Balanced"].append(compute_continual_metrics(bb, ba, na))

                # 3. M3 Dual-Subspace + Variability-Floor + Class-Balanced Gram (beta=0.35)
                m3_dual = DualSubspaceBalancedAnalyticLearner(ub_tr_dual.shape[1], proj_dim=1024, ridge_lambda=1.0, beta_etf=0.35, alpha_proto=0.35, seed=42 + ep)
                m3_dual.fit_base(ub_tr_dual, y_np[b_tr])
                bb = float((m3_dual.predict(ub_te_dual) == y_np[b_te]).mean())
                t_up = time.perf_counter()
                m3_dual.increment_classes(un_dual[sup], y_sup)
                lats.append((time.perf_counter() - t_up) * 1000.0)
                ba = float((m3_dual.predict(ub_te_dual) == y_np[b_te]).mean())
                na = float((m3_dual.predict(un_dual[qry]) == y_qry).mean())
                ep_res["M3_DualSubspace_VF_Balanced"].append(compute_continual_metrics(bb, ba, na))

                # 4. Frozen Prototype Mean (dual subspace)
                pm_tr = {c: ub_tr_dual[y_np[b_tr] == c] for c in base_cls}
                bb = float((predict_frozen_prototype_mean(pm_tr, ub_te_dual) == y_np[b_te]).mean())
                pm_inc = dict(pm_tr)
                for nc in novel_cls:
                    pm_inc[nc] = un_dual[sup][y_sup == nc]
                ba = float((predict_frozen_prototype_mean(pm_inc, ub_te_dual) == y_np[b_te]).mean())
                na = float((predict_frozen_prototype_mean(pm_inc, un_dual[qry]) == y_qry).mean())
                ep_res["Frozen_Prototype_Mean"].append(compute_continual_metrics(bb, ba, na))

                # 5. Naive Fine-Tune
                torch.manual_seed(42 + ep)
                clf = nn.Linear(zb_tr_m2.shape[1], num_classes).to(device)
                opt_ft = torch.optim.Adam(clf.parameters(), lr=1e-2)
                zbt, ybt = torch.from_numpy(zb_tr_m2).float().to(device), torch.from_numpy(y_np[b_tr]).long().to(device)
                for _ in range(25):
                    loss = F.cross_entropy(clf(zbt), ybt)
                    opt_ft.zero_grad(); loss.backward(); opt_ft.step()
                with torch.no_grad():
                    bb = float((clf(torch.from_numpy(zb_te_m2).float().to(device)).argmax(1).cpu().numpy() == y_np[b_te]).mean())
                znt, ynt = torch.from_numpy(zn_m2[sup]).float().to(device), torch.from_numpy(y_sup).long().to(device)
                for _ in range(30):
                    loss = F.cross_entropy(clf(znt), ynt)
                    opt_ft.zero_grad(); loss.backward(); opt_ft.step()
                with torch.no_grad():
                    ba = float((clf(torch.from_numpy(zb_te_m2).float().to(device)).argmax(1).cpu().numpy() == y_np[b_te]).mean())
                    na = float((clf(torch.from_numpy(zn_m2[qry]).float().to(device)).argmax(1).cpu().numpy() == y_qry).mean())
                ep_res["Naive_FineTune"].append(compute_continual_metrics(bb, ba, na))

            m3_fscil[f"{k_shot}-shot"] = {
                m: {
                    k: float(np.mean([r[k] for r in ep_res[m]]))
                    for k in ["base_acc_before", "base_acc_after", "novel_acc_after", "forgetting_rate", "harmonic_mean", "avg_incremental_acc"]
                }
                for m in methods_m3
            }
            m3_fscil[f"{k_shot}-shot"]["M3_DualSubspace_VF_Balanced"]["update_latency_ms"] = float(np.mean(lats))

    # Optional M3 Cross-Domain Transfer (H5 fixed with Dual-Subspace Balanced Gram!)
    m3_cross_domain: Dict[str, Any] = {}
    if target_name is not None:
        t_imgs, t_labels, t_names, _, t_meta, _ = _load_any_dataset(target_name, backbone_name, is_target=True, seed=77)
        tv_sp, tv_fr, _, _ = extract_full_cache(backbone, freq_ext, t_imgs, device=device, keep_patch_tokens=False)
        t_raw = F.normalize(torch.cat([tv_sp.float(), tv_fr.float()], dim=1), p=2, dim=1).numpy()
        with torch.no_grad():
            tz_m2 = adapter_m2(tv_sp.to(device), tv_fr.to(device))[0].cpu().numpy()
            tz_m3 = adapter_m3(tv_sp.to(device), tv_fr.to(device))[0].cpu().numpy()
        t_dual = build_dual_subspace_features(tz_m3, t_raw, beta=0.25)
        ty = t_labels.numpy()
        n_sp = 3 if mode == "cpu_smoke" else 5
        cd_res: Dict[str, Any] = {}
        for k_shot in [5, 10, 20]:
            per_m: Dict[str, List[float]] = {"M2_Collapsed_Adapter": [], "M3_PreAdapter_Balanced": [], "M3_DualSubspace_Balanced": []}
            n_sup_avg, n_qry_avg = 0, 0
            for s in range(n_sp):
                rng = np.random.default_rng(1200 + 29 * s + k_shot)
                sp_l, qr_l = [], []
                for c in range(len(t_names)):
                    pos = np.where(ty == c)[0]
                    ke = min(k_shot, max(1, len(pos) // 2))
                    ch = rng.choice(pos, size=ke, replace=False)
                    sp_l.append(ch); qr_l.append(np.setdiff1d(pos, ch))
                sup, qry = np.concatenate(sp_l), np.concatenate(qr_l)
                n_sup_avg, n_qry_avg = len(sup), len(qry)

                for m_name, feats in [
                    ("M2_Collapsed_Adapter", tz_m2),
                    ("M3_PreAdapter_Balanced", t_raw),
                    ("M3_DualSubspace_Balanced", t_dual),
                ]:
                    if m_name == "M2_Collapsed_Adapter":
                        cl = AnalyticContinualLearner(feats.shape[1], proj_dim=1024, ridge_lambda=10.0, seed=42 + s)
                    else:
                        cl = DualSubspaceBalancedAnalyticLearner(feats.shape[1], proj_dim=1024, ridge_lambda=1.0, alpha_proto=0.35, seed=42 + s)
                    cl.fit_base(feats[sup], ty[sup])
                    pr = cl.predict(feats[qry])
                    per_m[m_name].append(float(compute_classification_metrics(ty[qry], pr)["macro_f1"]))
            cd_res[f"{k_shot}-shot"] = {
                m: {"macro_f1_mean": float(np.mean(vs)), "macro_f1_std": float(np.std(vs))}
                for m, vs in per_m.items()
            }
            nb = nadeau_bengio_ttest(
                [a - b for a, b in zip(per_m["M3_DualSubspace_Balanced"], per_m["M2_Collapsed_Adapter"])],
                n_sup_avg, n_qry_avg,
            )
            cd_res[f"{k_shot}-shot"]["nb_M3_vs_M2"] = {**nb, "cohens_d": cohens_d(per_m["M3_DualSubspace_Balanced"], per_m["M2_Collapsed_Adapter"])}
        m3_cross_domain = {"source": data_meta["dataset"], "target": t_meta["dataset"], "results": cd_res}

    # ==================================================================
    # MILESTONE 4: Self-MuSc Patch Localization & ViM Subspace Open-Set
    # ==================================================================
    localizer = SelfMuScLocalizer(ref_max_tokens=1024, seed=42)
    ref_sel = tr_idx[: min(len(tr_idx), 120)]
    if normal_idx is not None:
        norm_tr = [i for i in tr_idx if int(y_np[i]) == normal_idx]
        if len(norm_tr) >= 4:
            ref_sel = np.array(norm_tr[: min(len(norm_tr), 120)])
    localizer.fit_reference(pt_all[ref_sel].float(), patch_grid)

    # Pre-compute top-k patch isolation scores for ALL items (fast vectorized batches)
    patch_iso_all = np.zeros(len(images), dtype=np.float64)
    for i in range(0, len(images), 64):
        b_pt = pt_all[i : i + 64].float().to(device)
        mp = localizer.compute_maps(b_pt, patch_grid, out_size=(images.shape[2], images.shape[3]))
        patch_iso_all[i : i + 64] = mp["top_k_patch_anomaly"].cpu().numpy()

    # Open-set evaluation using held-out classes
    os_partitions = build_openset_partitions(num_classes)
    os_methods_m4 = ["MSP", "Energy", "M2_Mahalanobis_EVT", "ViM_Only", "Patch_Isolation_Only", "M4_ViM_Patch_Energy"]
    os_acc_m4: Dict[str, List[Dict[str, float]]] = {m: [] for m in os_methods_m4}

    for p_idx, (known_cls, unk_cls) in enumerate(os_partitions):
        k_mask = np.isin(y_np, known_cls)
        u_mask = np.isin(y_np, unk_cls)
        k_map = {c: i for i, c in enumerate(known_cls)}
        yk = np.asarray([k_map[c] for c in y_np[k_mask]], dtype=np.int64)
        k_idx, u_idx = np.where(k_mask)[0], np.where(u_mask)[0]
        if len(u_idx) < 2 or min(int((yk == c).sum()) for c in np.unique(yk)) < 4:
            continue
        s1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=400 + p_idx)
        s_tr, s_ev = next(s1.split(np.arange(len(yk)), yk))
        s2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=500 + p_idx)
        s_ca, s_te = next(s2.split(np.arange(len(s_ev)), yk[s_ev]))
        i_tr, i_ca, i_te = k_idx[s_tr], k_idx[s_ev[s_ca]], k_idx[s_ev[s_te]]

        ad_os, pr_os = train_vf_or_base_adapter(
            v_sp_all[i_tr], v_fr_all[i_tr], torch.tensor(yk[s_tr], dtype=torch.long),
            len(known_cls), seed=42 + p_idx, device=device, epochs=epochs, lambda_vf=0.5,
        )
        ztr, ltr = _embed_logits(ad_os, pr_os, i_tr)
        zca, lca = _embed_logits(ad_os, pr_os, i_ca)
        zte, lte = _embed_logits(ad_os, pr_os, i_te)
        zu, lu = _embed_logits(ad_os, pr_os, u_idx)

        det_m2 = OpenSetDetector(mahalanobis_weight=0.65).fit(ztr, yk[s_tr], logits=ltr, cal_embeddings=zca, cal_logits=lca)
        sk_m2, su_m2 = det_m2.score(zte, lte), det_m2.score(zu, lu)

        det_m4 = ViMPatchOpenSetDetector(w_vim=0.45, w_energy=0.35, w_patch=0.20).fit(
            raw_cat_all[i_tr], raw_cat_all[i_ca], lca, patch_scores_cal=patch_iso_all[i_ca],
        )
        sk_m4 = det_m4.score(raw_cat_all[i_te], lte, patch_scores=patch_iso_all[i_te])
        su_m4 = det_m4.score(raw_cat_all[u_idx], lu, patch_scores=patch_iso_all[u_idx])
        yk_pred = lte.argmax(axis=1)

        pairs = {
            "MSP": (sk_m2["msp_ood"], su_m2["msp_ood"]),
            "Energy": (sk_m4["energy"], su_m4["energy"]),
            "M2_Mahalanobis_EVT": (sk_m2["combined_ood_score"], su_m2["combined_ood_score"]),
            "ViM_Only": (sk_m4["vim_residual"], su_m4["vim_residual"]),
            "Patch_Isolation_Only": (sk_m4["patch_isolation"], su_m4["patch_isolation"]),
            "M4_ViM_Patch_Energy": (sk_m4["combined_vim_score"], su_m4["combined_vim_score"]),
        }
        for m_name, (sk, su) in pairs.items():
            os_acc_m4[m_name].append(compute_openset_metrics(yk[s_ev[s_te]], yk_pred, sk, su))

    m4_openset = (
        {
            m: {k: float(np.mean([r[k] for r in os_acc_m4[m]])) for k in ["auroc", "aupr_out", "fpr_at_95tpr", "oscr", "h_score"]}
            for m in os_methods_m4
        }
        if any(os_acc_m4.values())
        else {}
    )

    # M4 XAI BBox localization comparison (when ground-truth YOLO boxes exist)
    m4_xai_bbox: Dict[str, Any] = {}
    if bboxes_all is not None and len(te_idx) > 0:
        eval_i = te_idx[: min(len(te_idx), 256)]
        vis_model = FreqProtoOWModel(num_classes=num_classes, backbone_name=backbone_name, embed_dim=128, mode="dual", use_etf=True, pretrained=(backbone_name != "cpu_tiny"), seed=42).to(device)
        vis_model.backbone.load_state_dict(backbone.state_dict())
        vis_model.adapter.load_state_dict(adapter_m3.state_dict())
        vis_model.prototypes.copy_(protos_m3)
        vis_model.eval()

        hm_proto_l, hm_self_l, hm_ad_l, hm_hyb_l = [], [], [], []
        for s_i in range(0, len(eval_i), 32):
            bi = eval_i[s_i : s_i + 32]
            p_hm, _ = vis_model.compute_patch_heatmap(images[bi].to(device))
            maps = localizer.compute_maps(pt_all[bi].float().to(device), patch_grid, out_size=(images.shape[2], images.shape[3]), proto_maps=p_hm)
            hm_proto_l.append(p_hm.cpu().numpy())
            hm_self_l.append(maps["self_musc_map"].cpu().numpy())
            hm_ad_l.append(maps["anomalydino_map"].cpu().numpy())
            hm_hyb_l.append(maps["hybrid_map"].cpu().numpy())

        e_boxes = [bboxes_all[int(k)] for k in eval_i]
        m4_xai_bbox = {
            "M2_Proto": compute_xai_bbox_metrics(np.concatenate(hm_proto_l, axis=0), e_boxes),
            "M4_SelfMuSc_ZeroRef": compute_xai_bbox_metrics(np.concatenate(hm_self_l, axis=0), e_boxes),
            "M4_AnomalyDINO": compute_xai_bbox_metrics(np.concatenate(hm_ad_l, axis=0), e_boxes),
            "M4_Hybrid": compute_xai_bbox_metrics(np.concatenate(hm_hyb_l, axis=0), e_boxes),
        }

    # ==================================================================
    # MILESTONE 5: Physics Spectral Restoration + Online LayerNorm/Gate TTA
    # ==================================================================
    restorer = PhysicsSpectralRestorer().to(device)
    rest_latency = restorer.benchmark_latency_ms(images[te_idx[: min(16, len(te_idx))]].to(device), repeats=3)
    m5_degradation: Dict[str, Dict[str, Dict[str, float]]] = {}

    for dmode in ("clean", "low_light", "motion_blur", "combined"):
        deg_te = apply_factory_degradation(images[te_idx], mode=dmode, seed=42)
        rest_te = restorer(deg_te.to(device)).cpu()

        vs_d, vf_d, _, _ = extract_full_cache(backbone, freq_ext, deg_te, device=device, keep_patch_tokens=False)
        vs_r, vf_r, _, _ = extract_full_cache(backbone, freq_ext, rest_te, device=device, keep_patch_tokens=False)

        with torch.no_grad():
            z_d, _ = adapter_m3(vs_d.to(device), vf_d.to(device))
            p_raw = F.softmax((z_d @ F.normalize(protos_m3, p=2, dim=1).T) * 10.0, dim=1).cpu().numpy()
            z_r, _ = adapter_m3(vs_r.to(device), vf_r.to(device))
            p_rest = F.softmax((z_r @ F.normalize(protos_m3, p=2, dim=1).T) * 10.0, dim=1).cpu().numpy()

        p_tta, _ = adapt_and_predict_tta(adapter_m3, protos_m3, vs_d, vf_d, steps=6, lr=1.5e-3, device=device)
        p_both, _ = adapt_and_predict_tta(adapter_m3, protos_m3, vs_r, vf_r, steps=6, lr=1.5e-3, device=device)

        # Streaming online mini-batch TTA (non-overlapping chunks of 32 images)
        p_b32_chunks = []
        for c_i in range(0, len(vs_r), 32):
            pb_c, _ = adapt_and_predict_tta(
                adapter_m3, protos_m3, vs_r[c_i : c_i + 32], vf_r[c_i : c_i + 32],
                steps=6, lr=1.5e-3, device=device,
            )
            p_b32_chunks.append(pb_c.numpy())
        p_b32 = np.concatenate(p_b32_chunks, axis=0)

        m5_degradation[dmode] = {}
        for m_name, probs in [
            ("M2_NoDefense", p_raw),
            ("M5_PhysicsRestore_Only", p_rest),
            ("M5_TTA_Only", p_tta.numpy()),
            ("M5_PhysicsRestore_plus_TTA", p_both.numpy()),
            ("M5_PhysicsRestore_plus_OnlineBatch32_TTA", p_b32),
        ]:
            cm = compute_classification_metrics(y_np[te_idx], probs.argmax(axis=1), y_prob=probs, minority_classes=minority_classes)
            m5_degradation[dmode][m_name] = {
                "accuracy": float(cm["accuracy"]),
                "macro_f1": float(cm["macro_f1"]),
                "minority_f1": float(cm["minority_f1"]),
                "ece": float(cm["ece"]),
            }

    # ==================================================================
    # MILESTONE 6: Logit Adjustment & Mondrian Conformal 3-Way Triage
    # ==================================================================
    tr_counts = [max(int((y_np[tr_idx] == c).sum()), 1) for c in range(num_classes)]
    adj = PostHocLogitAdjuster().fit(l_m3_val_adj, y_np[val_adj_idx], train_class_counts=tr_counts)
    p_te_uncal = _softmax_np(l_m3_te, scale=1.0)
    p_te_temp = adj.transform(l_m3_te, use_prior_adj=False)
    p_te_adj = adj.transform(l_m3_te, use_prior_adj=True)
    p_cal_cp_adj = adj.transform(l_m3_cal_cp, use_prior_adj=True)

    m_uncal = compute_classification_metrics(y_np[te_idx], p_te_uncal.argmax(axis=1), y_prob=p_te_uncal, minority_classes=minority_classes)
    m_temp = compute_classification_metrics(y_np[te_idx], p_te_temp.argmax(axis=1), y_prob=p_te_temp, minority_classes=minority_classes)
    m_adj = compute_classification_metrics(y_np[te_idx], p_te_adj.argmax(axis=1), y_prob=p_te_adj, minority_classes=minority_classes)

    conformal_sweep = []
    for alpha in (0.05, 0.10, 0.15, 0.20):
        cp_marg = MondrianConformalTriage(alpha=alpha, mondrian=False, normal_class_idx=normal_idx).fit(p_cal_cp_adj, y_np[cal_cp_idx])
        cp_mond = MondrianConformalTriage(alpha=alpha, mondrian=True, normal_class_idx=normal_idx).fit(p_cal_cp_adj, y_np[cal_cp_idx])
        conformal_sweep.append({
            "alpha": alpha,
            "target_coverage": round(1.0 - alpha, 2),
            "marginal": cp_marg.evaluate(p_te_adj, y_np[te_idx]),
            "mondrian": cp_mond.evaluate(p_te_adj, y_np[te_idx]),
        })

    m6_summary = {
        "n_val_adj": int(len(val_adj_idx)),
        "n_cal_cp": int(len(cal_cp_idx)),
        "fitted_temperature": round(adj.temperature_, 4),
        "fitted_prior_gamma": round(adj.gamma_, 4),
        "uncalibrated": {"macro_f1": float(m_uncal["macro_f1"]), "minority_f1": float(m_uncal["minority_f1"]), "ece": float(m_uncal["ece"])},
        "temp_scaled": {"macro_f1": float(m_temp["macro_f1"]), "minority_f1": float(m_temp["minority_f1"]), "ece": float(m_temp["ece"])},
        "logit_adjusted": {"macro_f1": float(m_adj["macro_f1"]), "minority_f1": float(m_adj["minority_f1"]), "ece": float(m_adj["ece"])},
        "conformal_sweep": conformal_sweep,
    }

    elapsed = time.perf_counter() - t0
    report: Dict[str, Any] = {
        "mode": mode,
        "is_synthetic_cpu_smoke": is_syn,
        "dataset": data_meta,
        "backbone": backbone_name,
        "device": str(device),
        "seeds": list(seeds),
        "epochs": epochs,
        "runtime_sec": round(elapsed, 2),
        "m3_plasticity_fscil": m3_fscil,
        "m3_cross_domain": m3_cross_domain,
        "m4_openset": m4_openset,
        "m4_xai_bbox": m4_xai_bbox,
        "m5_restorer_latency": rest_latency,
        "m5_degradation_tta": m5_degradation,
        "m6_logit_adj_and_conformal": m6_summary,
    }

    csv_rows: List[Dict[str, Any]] = []
    for shot, md in m3_fscil.items():
        for m, v in md.items():
            csv_rows.append({"milestone": "M3_FSCIL", "setting": shot, "method": m, "primary": round(v["harmonic_mean"], 4), "secondary": round(v["novel_acc_after"], 4), "tertiary": round(v["forgetting_rate"], 4)})
    for m, v in m4_openset.items():
        csv_rows.append({"milestone": "M4_OpenSet", "setting": "mean", "method": m, "primary": round(v["auroc"], 4), "secondary": round(v["oscr"], 4), "tertiary": round(v["fpr_at_95tpr"], 4)})
    for dm, md in m5_degradation.items():
        for m, v in md.items():
            csv_rows.append({"milestone": "M5_DegTTA", "setting": dm, "method": m, "primary": round(v["macro_f1"], 4), "secondary": round(v["accuracy"], 4), "tertiary": round(v["ece"], 4)})
    for row in conformal_sweep:
        for kind in ("marginal", "mondrian"):
            ev = row[kind]
            csv_rows.append({"milestone": "M6_Conformal", "setting": f"alpha={row['alpha']}", "method": kind, "primary": round(ev["worst_class_coverage"], 4), "secondary": round(ev["auto_resolved_rate"], 4), "tertiary": round(ev["auto_error_rate"], 4)})

    return report, csv_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="FreqProto-OW Milestones 3-6 Runner")
    parser.add_argument("--mode", choices=["cpu_smoke", "gpu_full"], default="cpu_smoke")
    parser.add_argument("--dataset", type=str, default="synthetic")
    parser.add_argument("--target-dataset", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--backbone", choices=["cpu_tiny", "dinov2_vits14", "resnet50"], default="cpu_tiny")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-cache", action="store_true")
    parser.add_argument("--out-tag", type=str, default=None)
    args = parser.parse_args()

    tgt = args.target_dataset
    if tgt is None and args.mode == "cpu_smoke":
        tgt = "synthetic_tgt"

    report, rows = run_milestones_3_to_6(
        mode=args.mode,
        dataset_name=args.dataset,
        target_name=tgt,
        backbone_name=args.backbone,
        seeds=args.seeds,
        epochs=args.epochs,
        device_str=args.device,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        save_cache=args.save_cache,
    )

    tag = args.out_tag if args.out_tag else args.mode
    out_json = ROOT / "results" / f"m36_summary_{tag}.json"
    out_csv = ROOT / "results" / f"m36_tables_{tag}.csv"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone in {report['runtime_sec']:.2f}s -> {out_json}")
    if "5-shot" in report["m3_plasticity_fscil"]:
        print("  M3 5-shot HM:", {k: round(v["harmonic_mean"], 3) for k, v in report["m3_plasticity_fscil"]["5-shot"].items()})
    if report["m4_openset"]:
        print("  M4 Open-Set AUROC:", {k: round(v["auroc"], 3) for k, v in report["m4_openset"].items()})
    print("  M5 Restorer Latency:", round(report["m5_restorer_latency"]["ms_per_image"], 2), "ms/img")
    print("  M5 Combined Macro-F1:", {k: round(v["macro_f1"], 3) for k, v in report["m5_degradation_tta"]["combined"].items()})
    print("  M6 α=0.10 Mondrian:", {k: round(v, 3) for k, v in report["m6_logit_adj_and_conformal"]["conformal_sweep"][1]["mondrian"].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
