"""Master experiment runner for FreqProto-OW.

Runs all 5 evaluation tracks end-to-end with zero leakage:
  Track 1: Closed-set imbalanced ablation (CE linear, Fixed-T, Spatial-Only, Fixed-T ETF, FreqProto-OW Full)
  Track 2: Open-set recognition (MSP, Energy, Mahalanobis, FreqProto-OW EVT)
  Track 3: Replay-free few-shot class-incremental continual learning (K in {1, 5, 10})
  Track 4: Low-light / motion-blur degradation robustness & RMG cost-sensitive analysis
  Track 5: Latent clustering geometry (Silhouette, DBI, ARI) & training-free patch XAI diagnostics

Supports:
  --mode cpu_smoke  : Fast CPU verification on procedural synthetic imbalanced textile data
  --mode gpu_full   : Full real-dataset run (Chenab, AITEX, TILDA-400, MVTec Textile) with DINOv2-ViT-S/14
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets_registry import (
    apply_factory_degradation,
    create_synthetic_textile_benchmark,
    load_dataset_with_metadata,
)
from src.etf_prototypes import AdaptiveTempETFLoss, compute_class_temperatures, generate_simplex_etf
from src.frequency_features import RadialSpectralExtractor
from src.metrics_utils import (
    cohens_d,
    compute_classification_metrics,
    compute_clustering_metrics,
    compute_continual_metrics,
    compute_openset_metrics,
    compute_oscr_curve,
    compute_rmg_inspection_cost,
    compute_xai_bbox_metrics,
    holm_bonferroni,
    paired_bootstrap_ci,
)
from src.model_freqproto import BackboneWrapper, CrossGatedFusionAdapter, FreqProtoOWModel
from src.openset_continual import (
    AnalyticContinualLearner,
    OpenSetDetector,
    predict_frozen_prototype_mean,
)


def set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def load_real_images_to_tensor(
    paths: Sequence[str], labels: Sequence[int], img_size: int = 224
) -> Tuple[torch.Tensor, torch.Tensor]:
    from PIL import Image

    imgs = []
    total = len(paths)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB").resize((img_size, img_size))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        imgs.append(np.transpose(arr, (2, 0, 1)))
        if (i + 1) % 500 == 0 or (i + 1) == total:
            print(f"  Loaded {i + 1}/{total} images ({img_size}x{img_size})")
    return torch.from_numpy(np.stack(imgs, axis=0)).float(), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def extract_cached_features(
    backbone: BackboneWrapper,
    freq_extractor: RadialSpectralExtractor,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    backbone.eval().to(device)
    freq_extractor.eval().to(device)
    v_sp_list, v_fr_list = [], []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size].to(device)
        vs, _, _ = backbone.forward_features(batch)
        vf = freq_extractor(batch)
        v_sp_list.append(vs.cpu())
        v_fr_list.append(vf.cpu())
    return torch.cat(v_sp_list, dim=0), torch.cat(v_fr_list, dim=0)


def train_adapter_variant(
    v_sp_tr: torch.Tensor,
    v_fr_tr: torch.Tensor,
    y_tr: torch.Tensor,
    v_sp_te: torch.Tensor,
    v_fr_te: torch.Tensor,
    num_classes: int,
    variant: str,
    seed: int,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 32,
    embed_dim: int = 128,
    lr: float = 3e-3,
) -> Dict[str, Any]:
    """Train one adapter/loss configuration on cached features (CPU/GPU friendly)."""
    set_seed(seed)
    classes, counts_t = torch.unique(y_tr, return_counts=True)
    class_counts = [max(int((y_tr == c).sum().item()), 1) for c in range(num_classes)]

    mode = "spatial_only" if variant == "FreqProto_SpatialOnly" else "dual"
    use_etf = variant != "Baseline_CE_Linear"
    use_adaptive_temp = variant in ("FreqProto_OW_Full", "FreqProto_SpatialOnly")
    use_margin = variant in ("FreqProto_OW_Full", "FreqProto_SpatialOnly", "FreqProto_FixedT_ETF")

    adapter = CrossGatedFusionAdapter(
        spatial_dim=v_sp_tr.shape[1],
        freq_dim=v_fr_tr.shape[1],
        embed_dim=embed_dim,
        dropout=0.15,
        mode=mode,
    ).to(device)

    if use_etf:
        prototypes = generate_simplex_etf(num_classes=num_classes, feat_dim=embed_dim, seed=seed).to(device)
        head = None
        criterion = AdaptiveTempETFLoss(
            class_counts=class_counts,
            tau0=0.10,
            alpha=0.25 if use_adaptive_temp else 0.0,
            margin=0.10 if use_margin else 0.0,
            lambda_align=0.25 if use_etf else 0.0,
            use_adaptive_temp=use_adaptive_temp,
            use_margin=use_margin,
        ).to(device)
        params = list(adapter.parameters())
    else:
        prototypes = None
        head = nn.Linear(embed_dim, num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        params = list(adapter.parameters()) + list(head.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loader = DataLoader(TensorDataset(v_sp_tr, v_fr_tr, y_tr), batch_size=batch_size, shuffle=True)

    adapter.train()
    if head is not None:
        head.train()

    for _ep in range(epochs):
        for bs, bf, by in loader:
            bs, bf, by = bs.to(device), bf.to(device), by.to(device)
            z, _ = adapter(bs, bf)
            if use_etf:
                assert prototypes is not None
                loss = criterion(z, by, prototypes)
            else:
                assert head is not None
                loss = criterion(head(z), by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    adapter.eval()
    if head is not None:
        head.eval()

    def _infer(vs: torch.Tensor, vf: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad():
            z, gate = adapter(vs.to(device), vf.to(device))
            if use_etf:
                assert prototypes is not None
                cos_sim = z @ F.normalize(prototypes, p=2, dim=1).T
                if isinstance(criterion, AdaptiveTempETFLoss):
                    temps = criterion.class_temps.to(device=z.device, dtype=z.dtype).unsqueeze(0)
                    logits = cos_sim / temps
                else:
                    logits = cos_sim * 10.0
            else:
                assert head is not None
                logits = head(z)
            probs = F.softmax(logits, dim=1)
        return (
            z.cpu().numpy(),
            logits.cpu().numpy(),
            probs.cpu().numpy(),
            gate.cpu().numpy(),
        )

    z_tr, l_tr, p_tr, g_tr = _infer(v_sp_tr, v_fr_tr)
    z_te, l_te, p_te, g_te = _infer(v_sp_te, v_fr_te)

    temps_used = (
        criterion.class_temps.cpu().numpy().tolist()
        if isinstance(criterion, AdaptiveTempETFLoss)
        else [0.10] * num_classes
    )

    return {
        "adapter": adapter,
        "head": head,
        "prototypes": prototypes.cpu() if prototypes is not None else None,
        "trainable_params": adapter.count_trainable_params()
        + (sum(p.numel() for p in head.parameters()) if head is not None else 0),
        "z_tr": z_tr,
        "logits_tr": l_tr,
        "probs_tr": p_tr,
        "gates_tr": g_tr,
        "z_te": z_te,
        "logits_te": l_te,
        "probs_te": p_te,
        "gates_te": g_te,
        "class_temps": temps_used,
    }


def run_all_tracks(
    mode: str,
    dataset_name: str,
    backbone_name: str,
    seeds: Sequence[int],
    epochs: int,
    device_str: str,
    data_dir: Path | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.perf_counter()
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    bboxes_all = None
    if dataset_name == "synthetic":
        images, labels, class_names, data_meta = create_synthetic_textile_benchmark(seed=42, img_size=64)
        is_synthetic = True
    else:
        if data_dir is None:
            data_dir = ROOT / "data" / "raw" / dataset_name
        paths, raw_labels, class_names, bboxes_all, ds_meta = load_dataset_with_metadata(data_dir)
        img_sz = 224 if backbone_name != "cpu_tiny" else 64
        images, labels = load_real_images_to_tensor(paths, raw_labels, img_size=img_sz)
        counts = [int((labels == c).sum().item()) for c in range(len(class_names))]
        data_meta = {
            "dataset": dataset_name,
            "is_synthetic_cpu_smoke": False,
            "img_size": img_sz,
            "class_names": class_names,
            "class_counts": counts,
            "format": ds_meta.get("format", "unknown"),
            "num_empty_skipped": ds_meta.get("num_empty_skipped", 0),
            "num_multiclass_images": ds_meta.get("num_multiclass_images", 0),
            "split_counts": ds_meta.get("split_counts", {}),
        }
        is_synthetic = False

    num_classes = len(class_names)
    minority_classes = sorted(
        range(num_classes), key=lambda c: int((labels == c).sum().item())
    )[:2]

    backbone = BackboneWrapper(
        name=backbone_name,
        pretrained=(backbone_name != "cpu_tiny"),
        freeze=True,
        seed=42,
    )
    freq_extractor = RadialSpectralExtractor(num_radial_bins=16, num_angle_bins=8)

    # Check parameter budget for DINOv2-S spec as well as actual backbone
    dinov2_adapter_params = CrossGatedFusionAdapter(spatial_dim=384, freq_dim=28, embed_dim=128).count_trainable_params()

    print(f"[{mode}] Dataset={data_meta['dataset']} n={len(labels)} C={num_classes} device={device}")
    print(f"[{mode}] Backbone={backbone_name} | DINOv2-S adapter trainable params={dinov2_adapter_params:,}")

    v_sp_all, v_fr_all = extract_cached_features(backbone, freq_extractor, images, device=device)

    # Pre-cache degraded features for Track 4
    degradation_modes = ["clean", "low_light", "motion_blur", "combined"]
    degraded_feats: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {"clean": (v_sp_all, v_fr_all)}
    for dmode in degradation_modes[1:]:
        deg_imgs = apply_factory_degradation(images, mode=dmode, seed=42)
        degraded_feats[dmode] = extract_cached_features(backbone, freq_extractor, deg_imgs, device=device)

    # ------------------------------------------------------------------
    # TRACK 1: Closed-Set & Imbalance Ablation
    # ------------------------------------------------------------------
    variants = [
        "Baseline_CE_Linear",
        "Baseline_FixedT_Contrastive",
        "FreqProto_SpatialOnly",
        "FreqProto_FixedT_ETF",
        "FreqProto_OW_Full",
    ]
    track1_runs: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
    last_full_artifacts: Dict[str, Any] = {}
    last_split_idx: Tuple[np.ndarray, np.ndarray] = (np.array([]), np.array([]))

    y_np = labels.numpy()
    for seed in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seed))
        tr_idx, te_idx = next(sss.split(np.arange(len(y_np)), y_np))
        last_split_idx = (tr_idx, te_idx)

        for v in variants:
            res = train_adapter_variant(
                v_sp_all[tr_idx], v_fr_all[tr_idx], labels[tr_idx],
                v_sp_all[te_idx], v_fr_all[te_idx],
                num_classes=num_classes,
                variant=v,
                seed=seed,
                device=device,
                epochs=epochs,
            )
            preds = res["probs_te"].argmax(axis=1)
            cm = compute_classification_metrics(
                y_np[te_idx], preds, y_prob=res["probs_te"], minority_classes=minority_classes
            )
            cm["trainable_params"] = res["trainable_params"]
            cm["mean_spatial_gate"] = float(np.mean(res["gates_te"]))
            cm["per_class_spatial_gate"] = {
                class_names[c]: float(np.mean(res["gates_te"][y_np[te_idx] == c]))
                for c in range(num_classes)
                if (y_np[te_idx] == c).any()
            }
            cm["class_temps"] = res["class_temps"]
            track1_runs[v].append(cm)
            if v == "FreqProto_OW_Full":
                last_full_artifacts = {"res": res, "tr_idx": tr_idx, "te_idx": te_idx, "seed": seed}

    track1_summary: Dict[str, Dict[str, Any]] = {}
    for v in variants:
        runs = track1_runs[v]
        track1_summary[v] = {
            "accuracy_mean": float(np.mean([r["accuracy"] for r in runs])),
            "accuracy_std": float(np.std([r["accuracy"] for r in runs])),
            "macro_f1_mean": float(np.mean([r["macro_f1"] for r in runs])),
            "macro_f1_std": float(np.std([r["macro_f1"] for r in runs])),
            "minority_f1_mean": float(np.mean([r["minority_f1"] for r in runs])),
            "minority_f1_std": float(np.std([r["minority_f1"] for r in runs])),
            "ece_mean": float(np.mean([r["ece"] for r in runs])),
            "brier_mean": float(np.mean([r["brier"] for r in runs])),
            "trainable_params": int(runs[0]["trainable_params"]),
            "mean_spatial_gate": float(np.mean([r["mean_spatial_gate"] for r in runs])),
            "per_class_spatial_gate": runs[-1]["per_class_spatial_gate"],
            "class_temps": runs[-1]["class_temps"],
        }

    # ------------------------------------------------------------------
    # TRACK 2: Open-Set Recognition (Hold out 2 classes across 3 partitions)
    # ------------------------------------------------------------------
    os_partitions = [
        ([0, 1, 2, 3, 4], [5, 6]),  # Hold out rare weave/edge defects (gray_stitch, selvet)
        ([0, 1, 2, 5, 6], [3, 4]),  # Hold out baekra & contamination
        ([0, 2, 3, 4, 5], [1, 6]),  # Hold out color_issues & selvet
    ]
    if num_classes < 7:
        if num_classes >= 3:
            k_unk = max(1, num_classes // 4)
            all_c = list(range(num_classes))
            os_partitions = [
                (all_c[:-k_unk], all_c[-k_unk:]),
            ]
        else:
            os_partitions = []

    os_methods = ["MSP", "Energy", "Mahalanobis", "FreqProto_OW_EVT"]
    os_metrics_by_method: Dict[str, List[Dict[str, float]]] = {m: [] for m in os_methods}
    representative_oscr: Dict[str, Dict[str, Any]] = {}

    for p_idx, (known_cls, unk_cls) in enumerate(os_partitions):
        k_mask = np.isin(y_np, known_cls)
        u_mask = np.isin(y_np, unk_cls)
        k_map = {c: i for i, c in enumerate(known_cls)}
        yk = np.asarray([k_map[c] for c in y_np[k_mask]], dtype=np.int64)
        k_indices = np.where(k_mask)[0]
        u_indices = np.where(u_mask)[0]
        if len(u_indices) < 2 or min(int((yk == c).sum()) for c in np.unique(yk)) < 4:
            continue

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=100 + p_idx)
        sub_tr, sub_eval = next(sss.split(np.arange(len(yk)), yk))
        # Split sub_eval into calibration (for EVT threshold) & test known (zero leakage)
        sss_cal = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=200 + p_idx)
        sub_cal_rel, sub_te_rel = next(sss_cal.split(np.arange(len(sub_eval)), yk[sub_eval]))
        idx_tr = k_indices[sub_tr]
        idx_cal = k_indices[sub_eval[sub_cal_rel]]
        idx_te_k = k_indices[sub_eval[sub_te_rel]]
        yk_tr = yk[sub_tr]
        yk_cal = yk[sub_eval[sub_cal_rel]]
        yk_te = yk[sub_eval[sub_te_rel]]

        res_os = train_adapter_variant(
            v_sp_all[idx_tr], v_fr_all[idx_tr], torch.tensor(yk_tr, dtype=torch.long),
            v_sp_all[idx_te_k], v_fr_all[idx_te_k],
            num_classes=len(known_cls),
            variant="FreqProto_OW_Full",
            seed=42 + p_idx,
            device=device,
            epochs=epochs,
        )
        # Extract cal & unknown embeddings/logits using the same frozen adapter
        adapter_os = res_os["adapter"].eval()
        protos_os = res_os["prototypes"].to(device)
        with torch.no_grad():
            z_cal_t, _ = adapter_os(v_sp_all[idx_cal].to(device), v_fr_all[idx_cal].to(device))
            l_cal_t = (z_cal_t @ F.normalize(protos_os, p=2, dim=1).T) * 10.0
            z_u_t, _ = adapter_os(v_sp_all[u_indices].to(device), v_fr_all[u_indices].to(device))
            l_u_t = (z_u_t @ F.normalize(protos_os, p=2, dim=1).T) * 10.0
        z_cal, l_cal = z_cal_t.cpu().numpy(), l_cal_t.cpu().numpy()
        z_u, l_u = z_u_t.cpu().numpy(), l_u_t.cpu().numpy()

        det = OpenSetDetector(mahalanobis_weight=0.65, target_known_tpr=0.95).fit(
            res_os["z_tr"], yk_tr, logits=res_os["logits_tr"],
            cal_embeddings=z_cal, cal_labels=yk_cal, cal_logits=l_cal,
        )
        sk_dict = det.score(res_os["z_te"], res_os["logits_te"])
        su_dict = det.score(z_u, l_u)
        yk_pred = res_os["probs_te"].argmax(axis=1)

        method_scores = {
            "MSP": (sk_dict["msp_ood"], su_dict["msp_ood"]),
            "Energy": (sk_dict["energy"], su_dict["energy"]),
            "Mahalanobis": (sk_dict["mahalanobis_min"], su_dict["mahalanobis_min"]),
            "FreqProto_OW_EVT": (sk_dict["combined_ood_score"], su_dict["combined_ood_score"]),
        }
        for m_name, (sk, su) in method_scores.items():
            om = compute_openset_metrics(yk_te, yk_pred, sk, su)
            os_metrics_by_method[m_name].append(om)
            if p_idx == 0:
                fpr_c, ccr_c, oscr_v = compute_oscr_curve(yk_te, yk_pred, sk, su)
                # Downsample curve cleanly for compact JSON
                step = max(1, len(fpr_c) // 60)
                representative_oscr[m_name] = {
                    "fpr": fpr_c[::step].round(4).tolist(),
                    "ccr": ccr_c[::step].round(4).tolist(),
                    "oscr": round(oscr_v, 4),
                    "auroc": round(om["auroc"], 4),
                }

    track2_summary = (
        {
            m: {
                k: float(np.mean([r[k] for r in os_metrics_by_method[m]]))
                for k in ["auroc", "aupr_out", "fpr_at_95tpr", "oscr", "h_score"]
            }
            for m in os_methods
        }
        if any(os_metrics_by_method.values())
        else {}
    )

    # ------------------------------------------------------------------
    # TRACK 3: Replay-Free Few-Shot Class-Incremental Continual Learning
    # ------------------------------------------------------------------
    k_shots_list = [1, 5, 10]
    fscil_methods = ["Naive_FineTune", "Frozen_Prototype_Mean", "FreqProto_Analytic_FSCIL"]
    fscil_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    base_cls = [0, 1, 2, 3, 4] if num_classes >= 7 else list(range(max(2, num_classes - 1)))
    novel_cls = [c for c in range(num_classes) if c not in base_cls]

    base_idx = np.where(np.isin(y_np, base_cls))[0]
    novel_idx = np.where(np.isin(y_np, novel_cls))[0]
    run_fscil = len(novel_cls) >= 1 and len(novel_idx) >= 2 and min(int((y_np[base_idx] == c).sum()) for c in base_cls) >= 3
    if run_fscil:
        sss_b = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        b_tr_rel, b_te_rel = next(sss_b.split(np.arange(len(base_idx)), y_np[base_idx]))
        b_tr_idx, b_te_idx = base_idx[b_tr_rel], base_idx[b_te_rel]

        # Train base FreqProto adapter on base classes only
        res_base = train_adapter_variant(
            v_sp_all[b_tr_idx], v_fr_all[b_tr_idx], labels[b_tr_idx],
            v_sp_all[b_te_idx], v_fr_all[b_te_idx],
            num_classes=len(base_cls),
            variant="FreqProto_OW_Full",
            seed=42,
            device=device,
            epochs=epochs,
        )
        base_adapter = res_base["adapter"].eval()
        with torch.no_grad():
            z_novel_pool = base_adapter(v_sp_all[novel_idx].to(device), v_fr_all[novel_idx].to(device))[0].cpu().numpy()
        y_novel_pool = y_np[novel_idx]
        z_b_tr, y_b_tr = res_base["z_tr"], y_np[b_tr_idx]
        z_b_te, y_b_te = res_base["z_te"], y_np[b_te_idx]
    else:
        k_shots_list = []

    for k_shot in k_shots_list:
        ep_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in fscil_methods}
        ep_latencies: List[float] = []
        for ep in range(3):
            rng = np.random.default_rng(300 + 17 * ep + k_shot)
            sup_parts, qry_parts = [], []
            for nc in novel_cls:
                nc_pos = np.where(y_novel_pool == nc)[0]
                k_eff = min(k_shot, max(1, len(nc_pos) // 2))
                chosen = rng.choice(nc_pos, size=k_eff, replace=False)
                rest = np.setdiff1d(nc_pos, chosen)
                sup_parts.append(chosen)
                qry_parts.append(rest)
            sup_i = np.concatenate(sup_parts)
            qry_i = np.concatenate(qry_parts)

            # Method A: FreqProto Analytic FSCIL (replay-free!)
            acl = AnalyticContinualLearner(in_dim=z_b_tr.shape[1], proj_dim=1024, ridge_lambda=10.0, seed=42 + ep)
            acl.fit_base(z_b_tr, y_b_tr)
            base_acc_before_acl = float((acl.predict(z_b_te) == y_b_te).mean())
            t_up = time.perf_counter()
            acl.increment_classes(z_novel_pool[sup_i], y_novel_pool[sup_i])
            ep_latencies.append((time.perf_counter() - t_up) * 1000.0)
            b_acc_acl = float((acl.predict(z_b_te) == y_b_te).mean())
            n_acc_acl = float((acl.predict(z_novel_pool[qry_i]) == y_novel_pool[qry_i]).mean())
            ep_metrics["FreqProto_Analytic_FSCIL"].append(
                compute_continual_metrics(base_acc_before_acl, b_acc_acl, n_acc_acl)
            )

            # Method B: Frozen Prototype Mean
            proto_tr = {c: z_b_tr[y_b_tr == c] for c in base_cls}
            b_before_pm = float((predict_frozen_prototype_mean(proto_tr, z_b_te) == y_b_te).mean())
            proto_inc = dict(proto_tr)
            for nc in novel_cls:
                proto_inc[nc] = z_novel_pool[sup_i][y_novel_pool[sup_i] == nc]
            b_after_pm = float((predict_frozen_prototype_mean(proto_inc, z_b_te) == y_b_te).mean())
            n_after_pm = float((predict_frozen_prototype_mean(proto_inc, z_novel_pool[qry_i]) == y_novel_pool[qry_i]).mean())
            ep_metrics["Frozen_Prototype_Mean"].append(
                compute_continual_metrics(b_before_pm, b_after_pm, n_after_pm)
            )

            # Method C: Naive Fine-Tuning on novel shots only (demonstrates catastrophic forgetting)
            torch.manual_seed(42 + ep)
            clf = nn.Linear(z_b_tr.shape[1], num_classes).to(device)
            opt_ft = torch.optim.Adam(clf.parameters(), lr=1e-2)
            zb_t = torch.from_numpy(z_b_tr).float().to(device)
            yb_t = torch.from_numpy(y_b_tr).long().to(device)
            for _ in range(25):
                loss = F.cross_entropy(clf(zb_t), yb_t)
                opt_ft.zero_grad(); loss.backward(); opt_ft.step()
            with torch.no_grad():
                b_before_ft = float((clf(torch.from_numpy(z_b_te).float().to(device)).argmax(1).cpu().numpy() == y_b_te).mean())
            zn_t = torch.from_numpy(z_novel_pool[sup_i]).float().to(device)
            yn_t = torch.from_numpy(y_novel_pool[sup_i]).long().to(device)
            for _ in range(30):
                loss = F.cross_entropy(clf(zn_t), yn_t)
                opt_ft.zero_grad(); loss.backward(); opt_ft.step()
            with torch.no_grad():
                b_after_ft = float((clf(torch.from_numpy(z_b_te).float().to(device)).argmax(1).cpu().numpy() == y_b_te).mean())
                n_after_ft = float((clf(torch.from_numpy(z_novel_pool[qry_i]).float().to(device)).argmax(1).cpu().numpy() == y_novel_pool[qry_i]).mean())
            ep_metrics["Naive_FineTune"].append(
                compute_continual_metrics(b_before_ft, b_after_ft, n_after_ft)
            )

        fscil_summary[f"{k_shot}-shot"] = {
            m: {
                key: float(np.mean([r[key] for r in ep_metrics[m]]))
                for key in ["base_acc_before", "base_acc_after", "novel_acc_after", "forgetting_rate", "harmonic_mean", "avg_incremental_acc"]
            }
            for m in fscil_methods
        }
        fscil_summary[f"{k_shot}-shot"]["FreqProto_Analytic_FSCIL"]["update_latency_ms"] = float(np.mean(ep_latencies))

    # ------------------------------------------------------------------
    # TRACK 4: Degradation Robustness & RMG Cost-Sensitive Analysis
    # ------------------------------------------------------------------
    tr_idx, te_idx = last_split_idx
    full_adapter = last_full_artifacts["res"]["adapter"].eval()
    full_protos = last_full_artifacts["res"]["prototypes"].to(device)
    degradation_summary: Dict[str, Dict[str, float]] = {}

    for dmode in degradation_modes:
        vs_d, vf_d = degraded_feats[dmode]
        with torch.no_grad():
            z_d, _ = full_adapter(vs_d[te_idx].to(device), vf_d[te_idx].to(device))
            l_d = (z_d @ F.normalize(full_protos, p=2, dim=1).T) * 10.0
            p_d = F.softmax(l_d, dim=1).cpu().numpy()
        cm_d = compute_classification_metrics(y_np[te_idx], p_d.argmax(axis=1), y_prob=p_d, minority_classes=minority_classes)
        degradation_summary[dmode] = {
            "accuracy": float(cm_d["accuracy"]),
            "macro_f1": float(cm_d["macro_f1"]),
            "minority_f1": float(cm_d["minority_f1"]),
            "ece": float(cm_d["ece"]),
        }

    # RMG Asymmetric Inspection Cost Curve (treat minority severe defects {cut, gray_stitch, selvet} as critical reject)
    critical_classes = [c for c in [2, 5, 6] if c < num_classes]
    y_crit = np.isin(y_np[te_idx], critical_classes).astype(np.int64)
    p_te_full = last_full_artifacts["res"]["probs_te"]
    p_crit = p_te_full[:, critical_classes].sum(axis=1)
    cost_curve = []
    for ratio in [1.0, 2.0, 5.0, 8.0, 10.0]:
        bayes_thr = 1.0 / (1.0 + ratio)
        y_flag_bayes = (p_crit >= bayes_thr).astype(np.int64)
        y_flag_argmax = np.isin(p_te_full.argmax(axis=1), critical_classes).astype(np.int64)
        c_bayes = compute_rmg_inspection_cost(y_crit, y_flag_bayes, cost_fn=ratio, cost_fp=1.0)
        c_arg = compute_rmg_inspection_cost(y_crit, y_flag_argmax, cost_fn=ratio, cost_fp=1.0)
        cost_curve.append({
            "cost_ratio_fn_fp": ratio,
            "bayes_thr": round(bayes_thr, 4),
            "cost_sensitive": c_bayes,
            "standard_argmax": c_arg,
        })

    # ------------------------------------------------------------------
    # TRACK 5: Latent Geometry & Training-Free Patch XAI Sample
    # ------------------------------------------------------------------
    cluster_full = compute_clustering_metrics(last_full_artifacts["res"]["z_te"], y_np[te_idx])
    # Compute 1 representative sample for Figure 6 (image + 2D-FFT spectrum + patch heatmap)
    vis_model = FreqProtoOWModel(
        num_classes=num_classes,
        backbone_name=backbone_name,
        embed_dim=128,
        mode="dual",
        use_etf=True,
        pretrained=(backbone_name != "cpu_tiny"),
        seed=42,
    ).to(device)
    vis_model.backbone.load_state_dict(backbone.state_dict())
    vis_model.adapter.load_state_dict(full_adapter.state_dict())
    vis_model.prototypes.copy_(full_protos)
    vis_model.eval()

    # Pick up to 3 visually distinct defect classes from test set
    sample_picks = []
    for target_c in [0, 2, 5]:
        matches = [idx for idx in te_idx if int(y_np[idx]) == target_c]
        if matches:
            sample_picks.append(int(matches[0]))
    if not sample_picks:
        sample_picks = [int(te_idx[0])]

    sample_imgs = images[sample_picks].to(device)
    _, spec_maps = freq_extractor(sample_imgs, return_spectrum=True)
    heatmaps, hm_preds = vis_model.compute_patch_heatmap(sample_imgs)

    xai_bbox_metrics: Dict[str, Any] = {}
    if bboxes_all is not None and len(te_idx) > 0:
        eval_idx = te_idx[: min(len(te_idx), 256)]
        hm_chunks = []
        for s_i in range(0, len(eval_idx), 32):
            batch_i = eval_idx[s_i : s_i + 32]
            b_hm, _ = vis_model.compute_patch_heatmap(images[batch_i].to(device))
            hm_chunks.append(b_hm.cpu().numpy())
        all_hm = np.concatenate(hm_chunks, axis=0)
        eval_boxes = [bboxes_all[int(k)] for k in eval_idx]
        xai_bbox_metrics = compute_xai_bbox_metrics(all_hm, eval_boxes, threshold=0.5)

    xai_samples_path = ROOT / "results" / f"xai_samples_{mode}.npz"
    np.savez_compressed(
        xai_samples_path,
        images=sample_imgs.cpu().numpy(),
        spectra=spec_maps.cpu().numpy(),
        heatmaps=heatmaps.cpu().numpy(),
        true_labels=y_np[sample_picks],
        pred_labels=hm_preds.cpu().numpy(),
        class_names=np.array(class_names),
    )

    # ------------------------------------------------------------------
    # Paired statistical summary across seeds (informational on 2-seed smoke; full on 5-seed GPU)
    # ------------------------------------------------------------------
    raw_p = [
        paired_bootstrap_ci(
            [r["macro_f1"] for r in track1_runs["FreqProto_OW_Full"]],
            [r["macro_f1"] for r in track1_runs["Baseline_FixedT_Contrastive"]],
            n_boot=500, seed=42,
        )["p_value"],
        paired_bootstrap_ci(
            [r["macro_f1"] for r in track1_runs["FreqProto_OW_Full"]],
            [r["macro_f1"] for r in track1_runs["FreqProto_SpatialOnly"]],
            n_boot=500, seed=43,
        )["p_value"],
    ]
    adj_p = holm_bonferroni(raw_p)
    stats_summary = {
        "H1_Full_vs_FixedT_macro_f1_d": cohens_d(
            [r["macro_f1"] for r in track1_runs["FreqProto_OW_Full"]],
            [r["macro_f1"] for r in track1_runs["Baseline_FixedT_Contrastive"]],
        ),
        "H2_Full_vs_Spatial_macro_f1_d": cohens_d(
            [r["macro_f1"] for r in track1_runs["FreqProto_OW_Full"]],
            [r["macro_f1"] for r in track1_runs["FreqProto_SpatialOnly"]],
        ),
        "note": (
            "CPU smoke run uses 2 seeds on synthetic data for pipeline verification only."
            if is_synthetic
            else "Real-dataset GPU statistical evaluation."
        ),
        "holm_p_H1_H2": [round(x, 5) for x in adj_p],
    }

    elapsed_sec = time.perf_counter() - t0
    summary: Dict[str, Any] = {
        "mode": mode,
        "is_synthetic_cpu_smoke": is_synthetic,
        "dataset": data_meta,
        "backbone": backbone_name,
        "device": str(device),
        "seeds": list(seeds),
        "epochs": epochs,
        "dinov2_s_adapter_trainable_params": int(dinov2_adapter_params),
        "runtime_sec": round(elapsed_sec, 2),
        "track1_closed_set_ablation": track1_summary,
        "track2_openset_recognition": track2_summary,
        "track2_oscr_curves": representative_oscr,
        "track3_continual_fscil": fscil_summary,
        "track4_degradation_robustness": degradation_summary,
        "track4_rmg_cost_curve": cost_curve,
        "track5_clustering_full": cluster_full,
        "track5_xai_bbox_metrics": xai_bbox_metrics,
        "xai_samples_file": str(xai_samples_path.name),
        "stats_summary": stats_summary,
    }

    # Flat CSV table for quick inspection & LaTeX ingestion
    csv_rows: List[Dict[str, Any]] = []
    for v, m in track1_summary.items():
        csv_rows.append({
            "track": "T1_ClosedSet",
            "method": v,
            "primary_metric": "macro_f1",
            "value": round(m["macro_f1_mean"], 4),
            "secondary_metric": "minority_f1",
            "secondary_value": round(m["minority_f1_mean"], 4),
            "ece_or_forgetting": round(m["ece_mean"], 4),
        })
    for m_name, m in track2_summary.items():
        csv_rows.append({
            "track": "T2_OpenSet",
            "method": m_name,
            "primary_metric": "auroc",
            "value": round(m["auroc"], 4),
            "secondary_metric": "oscr",
            "secondary_value": round(m["oscr"], 4),
            "ece_or_forgetting": round(m["fpr_at_95tpr"], 4),
        })
    for shot_k, methods_d in fscil_summary.items():
        for m_name, m in methods_d.items():
            csv_rows.append({
                "track": f"T3_FSCIL_{shot_k}",
                "method": m_name,
                "primary_metric": "harmonic_mean",
                "value": round(m["harmonic_mean"], 4),
                "secondary_metric": "novel_acc",
                "secondary_value": round(m["novel_acc_after"], 4),
                "ece_or_forgetting": round(m["forgetting_rate"], 4),
            })

    return summary, csv_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="FreqProto-OW Master Experiment Runner")
    parser.add_argument("--mode", choices=["cpu_smoke", "gpu_full"], default="cpu_smoke")
    parser.add_argument("--dataset", choices=["synthetic", "chenab", "aitex", "tilda", "mvtec_textile"], default="synthetic")
    parser.add_argument("--backbone", choices=["cpu_tiny", "dinov2_vits14", "resnet50", "resnet18", "vit_small_patch16_224"], default="cpu_tiny")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args()

    summary, csv_rows = run_all_tracks(
        mode=args.mode,
        dataset_name=args.dataset,
        backbone_name=args.backbone,
        seeds=args.seeds,
        epochs=args.epochs,
        device_str=args.device,
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )

    out_json = ROOT / "results" / f"exp_summary_{args.mode}.json"
    out_csv = ROOT / "results" / f"tables_{args.mode}.csv"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nDone in {summary['runtime_sec']:.2f}s")
    print(f"  Summary JSON -> {out_json}")
    print(f"  Tables CSV   -> {out_csv}")
    print("  Track 1 Macro-F1:", {k: round(v["macro_f1_mean"], 3) for k, v in summary["track1_closed_set_ablation"].items()})
    print("  Track 2 Open-Set AUROC:", {k: round(v["auroc"], 3) for k, v in summary["track2_openset_recognition"].items()})
    if "5-shot" in summary["track3_continual_fscil"]:
        print(
            "  Track 3 (5-shot) Forgetting:",
            {k: round(v["forgetting_rate"], 3) for k, v in summary["track3_continual_fscil"]["5-shot"].items()},
        )
    if summary.get("track5_xai_bbox_metrics"):
        print("  Track 5 XAI BBox:", {k: round(v, 4) if isinstance(v, float) else v for k, v in summary["track5_xai_bbox_metrics"].items()})


if __name__ == "__main__":
    main()
