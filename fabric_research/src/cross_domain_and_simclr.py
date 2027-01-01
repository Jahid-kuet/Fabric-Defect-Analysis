"""Controlled SimCLR baseline (Islam et al., 2026) & Cross-Domain Few-Shot
Generalization (Hypothesis H5: Source -> Target domain shift).

Features:
  1. `discover_dataset_dir`: auto-discovers datasets across local `data/raw/`
     and Kaggle `/kaggle/input/*` mounts.
  2. `SimCLRBaseline`: faithful NT-Xent contrastive baseline (T=0.1 vs T=0.8)
     with differentiable tensor augmentations and CUDA AMP FP16 support.
  3. `run_cross_domain_transfer`: evaluates Target-domain K-shot adaptation
     (K in {5, 10, 20}) comparing Target_Only_Linear, SimCLR_Source_Transfer,
     and FreqProto_ZeroRetrain_Analytic with Nadeau-Bengio corrected t-tests.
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
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets_registry import (
    apply_factory_degradation,
    create_synthetic_textile_benchmark,
    load_image_folder_dataset,
)
from src.frequency_features import RadialSpectralExtractor
from src.metrics_utils import (
    cohens_d,
    compute_classification_metrics,
    holm_bonferroni,
    nadeau_bengio_ttest,
)
from src.model_freqproto import BackboneWrapper, LightweightCPUConvBackbone
from src.openset_continual import AnalyticContinualLearner
from src.run_experiments import (
    extract_cached_features,
    load_real_images_to_tensor,
    set_seed,
    train_adapter_variant,
)


_DATASET_ALIASES: Dict[str, Tuple[str, ...]] = {
    "chenab": ("chenab", "fabric-defect-chenab", "chenab-textile", "fabricdd", "fabricdd.v2i", "fabric-defect"),
    "aitex": ("aitex", "aitex-fabric", "afid"),
    "tilda": ("tilda", "tilda-400", "tilda_400", "tilda400"),
    "mvtec_textile": ("mvtec_textile", "mvtec-ad", "mvtec", "carpet"),
}


def _looks_like_dataset_dir(d: Path) -> bool:
    """True when directory directly contains recognized dataset markers."""
    markers = ("data.yaml", "Defect_images", "NODefect_images", "images", "train", "valid")
    if any((d / m).exists() for m in markers):
        return True
    try:
        return any(c.is_dir() and c.name.lower() not in ("datasets", "input") for c in d.iterdir()) and any(
            c.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp") for c in d.rglob("*") if c.is_file()
        )
    except OSError:
        return False


def _walk_dirs(root: Path, max_depth: int = 4) -> List[Tuple[int, Path]]:
    """Breadth-first directory walk up to max_depth levels below root."""
    out: List[Tuple[int, Path]] = []
    queue: List[Tuple[int, Path]] = [(0, root)]
    while queue:
        depth, cur = queue.pop(0)
        if depth >= max_depth:
            continue
        try:
            children = sorted([c for c in cur.iterdir() if c.is_dir()])
        except OSError:
            continue
        for c in children:
            out.append((depth + 1, c))
            queue.append((depth + 1, c))
    return out


def discover_dataset_dir(
    dataset_key: str,
    search_roots: Optional[Sequence[str | Path]] = None,
) -> Optional[Path]:
    """Auto-discover a public fabric dataset folder locally or inside /kaggle/input/.

    Walks up to 4 levels deep to support both `/kaggle/input/<slug>` and newer
    Kaggle `/kaggle/input/datasets/<owner>/<slug>` mounts.
    """
    key = dataset_key.lower()
    aliases = _DATASET_ALIASES.get(key, (key,))
    skip_names = {"datasets", "input", "raw", "mask_images", "masks", "labels", "images", "train", "valid", "test"}

    roots: List[Path] = []
    if search_roots is not None:
        roots.extend(Path(r) for r in search_roots)
    else:
        roots.extend([ROOT / "data" / "raw", ROOT.parent, Path("/kaggle/input")])

    # 1. Exact direct child match under each root
    for root in roots:
        if not root.exists():
            continue
        direct = root / key
        if direct.is_dir():
            return direct

    # 2. Alias match walking up to depth 4 (preferring real dataset roots)
    matches: List[Tuple[int, int, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for depth, d in _walk_dirs(root, max_depth=4):
            name_l = d.name.lower()
            if name_l in skip_names:
                continue
            if any(alias in name_l for alias in aliases):
                has_marker = 0 if (
                    (d / "data.yaml").is_file()
                    or ((d / "Defect_images").is_dir() and (d / "NODefect_images").is_dir())
                    or ((d / "images").is_dir() and (d / "labels").is_dir())
                    or (d / "train" / "images").is_dir()
                ) else 1
                matches.append((has_marker, depth, d))

    if matches:
        matches.sort(key=lambda t: (t[0], t[1], str(t[2])))
        return matches[0][2]

    return None


def simclr_augment(images: torch.Tensor, seed: Optional[int] = None) -> torch.Tensor:
    """Fast differentiable tensor-level stochastic augmentations for SimCLR."""
    if seed is not None:
        torch.manual_seed(int(seed))
    bsz, ch, h, w = images.shape
    x = images.clone()

    # Random horizontal flip
    hflip = torch.rand(bsz, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(hflip, torch.flip(x, dims=[-1]), x)

    # Random vertical flip
    vflip = torch.rand(bsz, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(vflip, torch.flip(x, dims=[-2]), x)

    # Mild brightness & contrast jitter (preserves texture defects while varying lighting)
    brightness = 0.85 + 0.30 * torch.rand(bsz, 1, 1, 1, device=x.device, dtype=x.dtype)
    contrast = 0.85 + 0.30 * torch.rand(bsz, 1, 1, 1, device=x.device, dtype=x.dtype)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    x = ((x - mean) * contrast + mean) * brightness

    # Small random Gaussian sensor noise
    noise_mask = (torch.rand(bsz, 1, 1, 1, device=x.device) < 0.5).to(x.dtype)
    x = x + 0.02 * noise_mask * torch.randn_like(x)

    # Light random padded crop (keeps 85-100% spatial extent)
    pad = max(2, min(h, w) // 16)
    x_pad = F.pad(x.clamp(0.0, 1.0), (pad, pad, pad, pad), mode="reflect")
    dy = torch.randint(0, 2 * pad + 1, (bsz,), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (bsz,), device=x.device)
    cropped = torch.stack(
        [x_pad[i, :, int(dy[i]) : int(dy[i]) + h, int(dx[i]) : int(dx[i]) + w] for i in range(bsz)],
        dim=0,
    )
    return cropped.clamp(0.0, 1.0)


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Normalized Temperature-scaled Cross-Entropy (NT-Xent) loss for SimCLR."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    bsz = z1.shape[0]
    if bsz < 2:
        raise ValueError("NT-Xent requires batch size >= 2")

    z1_n = F.normalize(z1, p=2, dim=1)
    z2_n = F.normalize(z2, p=2, dim=1)
    z_all = torch.cat([z1_n, z2_n], dim=0)  # [2B, D]

    sim = (z_all @ z_all.T) / float(temperature)
    mask = torch.eye(2 * bsz, dtype=torch.bool, device=z_all.device)
    sim = sim.masked_fill(mask, float("-inf"))

    # Positive pairs: (i, i+B) and (i+B, i)
    pos_idx = torch.cat(
        [torch.arange(bsz, 2 * bsz, device=z_all.device), torch.arange(0, bsz, device=z_all.device)],
        dim=0,
    )
    return F.cross_entropy(sim, pos_idx)


class SimCLRBaseline(nn.Module):
    """Faithful SimCLR baseline mirroring Islam et al. (2026) with AMP support."""

    def __init__(
        self,
        encoder_name: str = "cpu_tiny",
        proj_dim: int = 128,
        pretrained: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        torch.manual_seed(int(seed))

        if encoder_name == "cpu_tiny":
            self.encoder: nn.Module = LightweightCPUConvBackbone(embed_dim=128)
            self.feat_dim = 128
        elif encoder_name in ("resnet18", "resnet50"):
            import torchvision.models as tvm

            weights = "DEFAULT" if pretrained else None
            base = getattr(tvm, encoder_name)(weights=weights)
            self.feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base
        else:
            raise ValueError(f"Unsupported SimCLR encoder: {encoder_name}")

        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feat_dim, int(proj_dim)),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        z = self.projector(h)
        return h, z


def pretrain_simclr(
    model: SimCLRBaseline,
    images: torch.Tensor,
    temperature: float = 0.1,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 3e-4,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Self-supervised NT-Xent pretraining with CUDA AMP FP16 when available."""
    set_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loader = DataLoader(TensorDataset(images), batch_size=min(batch_size, len(images)), shuffle=True, drop_last=(len(images) >= batch_size * 2))
    loss_history: List[float] = []

    for _ep in range(epochs):
        ep_losses: List[float] = []
        for (bx,) in loader:
            if bx.shape[0] < 2:
                continue
            bx = bx.to(dev)
            v1 = simclr_augment(bx)
            v2 = simclr_augment(bx)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                _, z1 = model(v1)
                _, z2 = model(v2)
                loss = nt_xent_loss(z1.float(), z2.float(), temperature=temperature)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            ep_losses.append(float(loss.detach().cpu().item()))
        scheduler.step()
        loss_history.append(float(np.mean(ep_losses)) if ep_losses else 0.0)

    model.eval()
    return {"final_loss": loss_history[-1] if loss_history else 0.0, "loss_history": loss_history}


@torch.no_grad()
def _extract_simclr_features(
    model: SimCLRBaseline, images: torch.Tensor, device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    model.eval().to(device)
    feats = []
    for i in range(0, len(images), batch_size):
        bx = images[i : i + batch_size].to(device)
        feats.append(F.normalize(model.encode(bx).float(), p=2, dim=1).cpu())
    return torch.cat(feats, dim=0)


def evaluate_linear_probe(
    feats_tr: torch.Tensor,
    y_tr: torch.Tensor,
    feats_te: torch.Tensor,
    y_te: torch.Tensor,
    num_classes: int,
    minority_classes: Optional[Sequence[int]] = None,
    epochs: int = 40,
    lr: float = 2e-2,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> Dict[str, Any]:
    """Train a linear classifier on frozen features and compute metrics."""
    set_seed(seed)
    dev = torch.device(device)
    clf = nn.Linear(feats_tr.shape[1], num_classes).to(dev)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-3)
    xtr, ytr = feats_tr.to(dev), y_tr.to(dev)
    xte = feats_te.to(dev)

    clf.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(clf(xtr), ytr)
        loss.backward()
        opt.step()

    clf.eval()
    with torch.no_grad():
        probs = F.softmax(clf(xte), dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    cm = compute_classification_metrics(y_te.numpy(), preds, y_prob=probs, minority_classes=minority_classes)
    cm["linear_acc"] = cm["accuracy"]
    return cm


def evaluate_finetune(
    model: SimCLRBaseline,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    num_classes: int,
    minority_classes: Optional[Sequence[int]] = None,
    epochs: int = 6,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Light end-to-end fine-tuning of SimCLR encoder + linear head."""
    import copy

    set_seed(seed)
    dev = torch.device(device)
    enc = copy.deepcopy(model.encoder).to(dev)
    head = nn.Linear(model.feat_dim, num_classes).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-4)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=min(batch_size, len(x_tr)), shuffle=True)
    enc.train()
    head.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(dev), by.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                logits = head(enc(bx))
                loss = F.cross_entropy(logits, by)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

    enc.eval()
    head.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(x_te), batch_size):
            bx = x_te[i : i + batch_size].to(dev)
            probs_list.append(F.softmax(head(enc(bx)).float(), dim=1).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    cm = compute_classification_metrics(y_te.numpy(), probs.argmax(axis=1), y_prob=probs, minority_classes=minority_classes)
    cm["finetuned_acc"] = cm["accuracy"]
    return cm


def _build_synthetic_target_domain(seed: int = 123) -> Tuple[torch.Tensor, torch.Tensor, List[str], Dict[str, Any]]:
    """Domain-shifted synthetic textile benchmark (different counts, low-light + blur)."""
    imgs, labels, names, meta = create_synthetic_textile_benchmark(
        seed=seed,
        img_size=64,
        class_counts=[60, 50, 45, 40, 35, 35, 35],  # balanced target factory shift
    )
    shifted = apply_factory_degradation(imgs, mode="low_light", gamma=0.55, noise_std=0.025, seed=seed)
    meta["dataset"] = "synthetic_target_shifted_domain"
    return shifted, labels, names, meta


def _load_domain(
    key: str,
    backbone_name: str,
    is_target: bool,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Dict[str, Any], bool]:
    if key.startswith("synthetic"):
        if is_target:
            x, y, names, meta = _build_synthetic_target_domain(seed=seed + 100)
        else:
            x, y, names, meta = create_synthetic_textile_benchmark(seed=seed, img_size=64)
        return x, y, names, meta, True

    ds_dir = discover_dataset_dir(key)
    if ds_dir is None:
        raise FileNotFoundError(
            f"Could not find dataset '{key}' locally or under /kaggle/input/. "
            f"Run `python src/download_datasets.py --dataset {key}` or attach it in Kaggle."
        )
    paths, raw_labels, class_names = load_image_folder_dataset(ds_dir)
    img_sz = 224 if backbone_name != "cpu_tiny" else 64
    x, y = load_real_images_to_tensor(paths, raw_labels, img_size=img_sz)
    counts = [int((y == c).sum().item()) for c in range(len(class_names))]
    meta = {
        "dataset": key,
        "resolved_dir": str(ds_dir),
        "is_synthetic_cpu_smoke": False,
        "img_size": img_sz,
        "class_names": class_names,
        "class_counts": counts,
    }
    return x, y, class_names, meta, False


def _softmax_np(scores: np.ndarray, scale: float = 5.0) -> np.ndarray:
    s = scores * scale
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def run_cross_domain_transfer(
    mode: str,
    source_name: str,
    target_name: str,
    backbone_name: str,
    simclr_encoder: str,
    seeds: Sequence[int],
    epochs: int,
    simclr_epochs: int,
    device_str: str,
    n_splits: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))

    x_src, y_src, src_names, src_meta, is_syn_src = _load_domain(source_name, backbone_name, is_target=False, seed=42)
    x_tgt, y_tgt, tgt_names, tgt_meta, is_syn_tgt = _load_domain(target_name, backbone_name, is_target=True, seed=42)
    is_synthetic = is_syn_src or is_syn_tgt
    num_src_classes = len(src_names)
    num_tgt_classes = len(tgt_names)
    src_minor = sorted(range(num_src_classes), key=lambda c: int((y_src == c).sum().item()))[:2]

    splits_k = int(n_splits) if n_splits is not None else (3 if mode == "cpu_smoke" else 10)
    print(f"[CrossDomain/{mode}] source={src_meta['dataset']} (n={len(y_src)}, C={num_src_classes}) -> target={tgt_meta['dataset']} (n={len(y_tgt)}, C={num_tgt_classes}) | device={device}")

    # 1. Source SimCLR Temperature Audit (T=0.1 vs T=0.8 — Islam et al., 2026)
    sss_src = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=int(seeds[0]))
    src_tr, src_te = next(sss_src.split(np.arange(len(y_src)), y_src.numpy()))

    simclr_audit: Dict[str, Dict[str, Any]] = {}
    simclr_t01_model: Optional[SimCLRBaseline] = None

    for temp in (0.1, 0.8):
        t_key = f"SimCLR_{simclr_encoder}_T{temp}"
        sc_model = SimCLRBaseline(
            encoder_name=simclr_encoder,
            proj_dim=128,
            pretrained=(simclr_encoder != "cpu_tiny"),
            seed=int(seeds[0]),
        )
        pt_info = pretrain_simclr(
            sc_model,
            x_src[src_tr],
            temperature=temp,
            epochs=simclr_epochs,
            batch_size=64,
            device=device,
            seed=int(seeds[0]),
        )
        f_tr = _extract_simclr_features(sc_model, x_src[src_tr], device=device)
        f_te = _extract_simclr_features(sc_model, x_src[src_te], device=device)
        lin_m = evaluate_linear_probe(
            f_tr, y_src[src_tr], f_te, y_src[src_te],
            num_classes=num_src_classes, minority_classes=src_minor,
            seed=int(seeds[0]), device=device,
        )
        ft_m = evaluate_finetune(
            sc_model, x_src[src_tr], y_src[src_tr], x_src[src_te], y_src[src_te],
            num_classes=num_src_classes, minority_classes=src_minor,
            epochs=4 if mode == "cpu_smoke" else 10,
            device=device, seed=int(seeds[0]),
        )
        simclr_audit[t_key] = {
            "temperature": temp,
            "final_pretrain_loss": round(pt_info["final_loss"], 4),
            "linear_acc": float(lin_m["linear_acc"]),
            "finetuned_acc": float(ft_m["finetuned_acc"]),
            "macro_f1": float(ft_m["macro_f1"]),
            "minority_f1": float(ft_m["minority_f1"]),
            "ece": float(ft_m["ece"]),
            "brier": float(ft_m["brier"]),
        }
        if temp == 0.1:
            simclr_t01_model = sc_model

    assert simclr_t01_model is not None

    # 2. Source FreqProto-OW reference metrics & frozen source adapter for H5
    backbone = BackboneWrapper(
        name=backbone_name,
        pretrained=(backbone_name != "cpu_tiny"),
        freeze=True,
        seed=42,
    )
    freq_ext = RadialSpectralExtractor(num_radial_bins=16, num_angle_bins=8)

    vs_src, vf_src = extract_cached_features(backbone, freq_ext, x_src, device=device)
    vs_tgt, vf_tgt = extract_cached_features(backbone, freq_ext, x_tgt, device=device)

    src_fp_res = train_adapter_variant(
        vs_src[src_tr], vf_src[src_tr], y_src[src_tr],
        vs_src[src_te], vf_src[src_te],
        num_classes=num_src_classes,
        variant="FreqProto_OW_Full",
        seed=int(seeds[0]),
        device=device,
        epochs=epochs,
    )
    src_fp_metrics = compute_classification_metrics(
        y_src[src_te].numpy(),
        src_fp_res["probs_te"].argmax(axis=1),
        y_prob=src_fp_res["probs_te"],
        minority_classes=src_minor,
    )
    simclr_audit["FreqProto_OW_Full"] = {
        "temperature": -1.0,
        "final_pretrain_loss": 0.0,
        "linear_acc": float(src_fp_metrics["accuracy"]),
        "finetuned_acc": float(src_fp_metrics["accuracy"]),
        "macro_f1": float(src_fp_metrics["macro_f1"]),
        "minority_f1": float(src_fp_metrics["minority_f1"]),
        "ece": float(src_fp_metrics["ece"]),
        "brier": float(src_fp_metrics["brier"]),
    }

    # Pre-extract frozen target features for all 3 transfer methods
    src_adapter = src_fp_res["adapter"].eval()
    with torch.no_grad():
        z_tgt_fp, _ = src_adapter(vs_tgt.to(device), vf_tgt.to(device))
        z_tgt_fp_np = F.normalize(z_tgt_fp.float(), p=2, dim=1).cpu().numpy()

    f_tgt_simclr = _extract_simclr_features(simclr_t01_model, x_tgt, device=device)
    f_tgt_raw = F.normalize(torch.cat([vs_tgt.float(), vf_tgt.float()], dim=1), p=2, dim=1)
    y_tgt_np = y_tgt.numpy()

    # 3. Cross-Domain K-Shot Adaptation (K in {5, 10, 20})
    k_shots_list = [5, 10, 20]
    methods = ["Target_Only_Linear", "SimCLR_Source_Transfer", "FreqProto_ZeroRetrain_Analytic"]
    cd_summary: Dict[str, Dict[str, Any]] = {}
    h5_stats: Dict[str, Dict[str, Any]] = {}

    for k_shot in k_shots_list:
        per_m: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
        latencies_ms: List[float] = []
        n_train_avg = 0
        n_test_avg = 0

        for s_idx in range(splits_k):
            rng = np.random.default_rng(700 + 31 * s_idx + k_shot)
            sup_parts, qry_parts = [], []
            for c in range(num_tgt_classes):
                c_pos = np.where(y_tgt_np == c)[0]
                k_eff = min(k_shot, max(1, len(c_pos) // 2))
                chosen = rng.choice(c_pos, size=k_eff, replace=False)
                rest = np.setdiff1d(c_pos, chosen)
                sup_parts.append(chosen)
                qry_parts.append(rest)
            sup_idx = np.concatenate(sup_parts)
            qry_idx = np.concatenate(qry_parts)
            n_train_avg = len(sup_idx)
            n_test_avg = len(qry_idx)

            # Method A: Target-Only Linear (frozen raw spatial+freq features, no source adapter)
            m_to = evaluate_linear_probe(
                f_tgt_raw[sup_idx], y_tgt[sup_idx], f_tgt_raw[qry_idx], y_tgt[qry_idx],
                num_classes=num_tgt_classes, epochs=35, seed=42 + s_idx, device=device,
            )
            per_m["Target_Only_Linear"].append({
                "accuracy": float(m_to["accuracy"]),
                "macro_f1": float(m_to["macro_f1"]),
                "ece": float(m_to["ece"]),
            })

            # Method B: SimCLR-Source Linear Transfer (T=0.1)
            m_sc = evaluate_linear_probe(
                f_tgt_simclr[sup_idx], y_tgt[sup_idx], f_tgt_simclr[qry_idx], y_tgt[qry_idx],
                num_classes=num_tgt_classes, epochs=35, seed=42 + s_idx, device=device,
            )
            per_m["SimCLR_Source_Transfer"].append({
                "accuracy": float(m_sc["accuracy"]),
                "macro_f1": float(m_sc["macro_f1"]),
                "ece": float(m_sc["ece"]),
            })

            # Method C: FreqProto Zero-Retrain Analytic Adaptation (milliseconds!)
            t_ad = time.perf_counter()
            acl = AnalyticContinualLearner(
                in_dim=z_tgt_fp_np.shape[1], proj_dim=1024, ridge_lambda=8.0, seed=42 + s_idx
            )
            acl.fit_base(z_tgt_fp_np[sup_idx], y_tgt_np[sup_idx])
            scores = acl.predict_scores(z_tgt_fp_np[qry_idx])
            latencies_ms.append((time.perf_counter() - t_ad) * 1000.0)
            probs = _softmax_np(scores, scale=5.0)
            preds = np.asarray([acl.class_order_[i] for i in scores.argmax(axis=1)], dtype=np.int64)
            m_fp = compute_classification_metrics(y_tgt_np[qry_idx], preds, y_prob=probs)
            per_m["FreqProto_ZeroRetrain_Analytic"].append({
                "accuracy": float(m_fp["accuracy"]),
                "macro_f1": float(m_fp["macro_f1"]),
                "ece": float(m_fp["ece"]),
            })

        shot_key = f"{k_shot}-shot"
        cd_summary[shot_key] = {}
        for m in methods:
            cd_summary[shot_key][m] = {
                "accuracy_mean": float(np.mean([r["accuracy"] for r in per_m[m]])),
                "accuracy_std": float(np.std([r["accuracy"] for r in per_m[m]])),
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in per_m[m]])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in per_m[m]])),
                "ece_mean": float(np.mean([r["ece"] for r in per_m[m]])),
            }
        cd_summary[shot_key]["FreqProto_ZeroRetrain_Analytic"]["adapt_latency_ms"] = float(np.mean(latencies_ms))

        # Nadeau-Bengio corrected resampled paired t-test (H5)
        fp_f1 = [r["macro_f1"] for r in per_m["FreqProto_ZeroRetrain_Analytic"]]
        sc_f1 = [r["macro_f1"] for r in per_m["SimCLR_Source_Transfer"]]
        to_f1 = [r["macro_f1"] for r in per_m["Target_Only_Linear"]]
        nb_vs_sc = nadeau_bengio_ttest([a - b for a, b in zip(fp_f1, sc_f1)], n_train_avg, n_test_avg)
        nb_vs_to = nadeau_bengio_ttest([a - b for a, b in zip(fp_f1, to_f1)], n_train_avg, n_test_avg)
        adj = holm_bonferroni([nb_vs_sc["p_value"], nb_vs_to["p_value"]])
        h5_stats[shot_key] = {
            "vs_SimCLR_Source_Transfer": {**nb_vs_sc, "cohens_d": cohens_d(fp_f1, sc_f1), "p_holm": adj[0]},
            "vs_Target_Only_Linear": {**nb_vs_to, "cohens_d": cohens_d(fp_f1, to_f1), "p_holm": adj[1]},
        }

    elapsed = time.perf_counter() - t0
    report: Dict[str, Any] = {
        "mode": mode,
        "is_synthetic_cpu_smoke": is_synthetic,
        "source_dataset": src_meta,
        "target_dataset": tgt_meta,
        "backbone": backbone_name,
        "simclr_encoder": simclr_encoder,
        "simclr_epochs": simclr_epochs,
        "epochs": epochs,
        "n_splits": splits_k,
        "device": str(device),
        "runtime_sec": round(elapsed, 2),
        "simclr_temperature_audit": simclr_audit,
        "cross_domain_few_shot": cd_summary,
        "h5_nadeau_bengio_tests": h5_stats,
    }

    csv_rows: List[Dict[str, Any]] = []
    for k, v in simclr_audit.items():
        csv_rows.append({
            "section": "SimCLR_Temp_Audit",
            "shot": "source_full",
            "method": k,
            "accuracy": round(v["finetuned_acc"], 4),
            "macro_f1": round(v["macro_f1"], 4),
            "minority_f1": round(v["minority_f1"], 4),
            "ece": round(v["ece"], 4),
        })
    for shot_k, md in cd_summary.items():
        for m, v in md.items():
            csv_rows.append({
                "section": "CrossDomain_H5",
                "shot": shot_k,
                "method": m,
                "accuracy": round(v["accuracy_mean"], 4),
                "macro_f1": round(v["macro_f1_mean"], 4),
                "minority_f1": float("nan"),
                "ece": round(v["ece_mean"], 4),
            })

    return report, csv_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled SimCLR Baseline & Cross-Domain Transfer (H5)")
    parser.add_argument("--mode", choices=["cpu_smoke", "gpu_full"], default="cpu_smoke")
    parser.add_argument("--source", type=str, default="synthetic_src")
    parser.add_argument("--target", type=str, default="synthetic_tgt")
    parser.add_argument("--backbone", choices=["cpu_tiny", "dinov2_vits14", "resnet50"], default="cpu_tiny")
    parser.add_argument("--simclr-encoder", choices=["cpu_tiny", "resnet18", "resnet50"], default="cpu_tiny")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--simclr-epochs", type=int, default=8)
    parser.add_argument("--splits", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-tag", type=str, default=None, help="Optional filename tag (e.g. chenab_to_aitex)")
    args = parser.parse_args()

    report, rows = run_cross_domain_transfer(
        mode=args.mode,
        source_name=args.source,
        target_name=args.target,
        backbone_name=args.backbone,
        simclr_encoder=args.simclr_encoder,
        seeds=args.seeds,
        epochs=args.epochs,
        simclr_epochs=args.simclr_epochs,
        device_str=args.device,
        n_splits=args.splits,
    )

    tag = args.out_tag if args.out_tag else args.mode
    out_json = ROOT / "results" / f"cross_domain_simclr_{tag}.json"
    out_csv = ROOT / "results" / f"cross_domain_simclr_{tag}.csv"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone in {report['runtime_sec']:.2f}s")
    print(f"  JSON -> {out_json}")
    print(f"  CSV  -> {out_csv}")
    print("  SimCLR Audit Macro-F1:", {k: round(v["macro_f1"], 3) for k, v in report["simclr_temperature_audit"].items()})
    print("  H5 10-shot Macro-F1:  ", {k: round(v["macro_f1_mean"], 3) for k, v in report["cross_domain_few_shot"]["10-shot"].items()})


if __name__ == "__main__":
    main()
