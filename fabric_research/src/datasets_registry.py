"""Public fabric-defect dataset registry, deterministic leak-free split builder,
factory degradation transforms (low-light, motion blur), and procedural synthetic
textile benchmark strictly for CPU smoke verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold


DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "chenab": {
        "name": "Chenab Textile Fabric Defect Dataset (Islam et al., 2026)",
        "source_url": "https://tinyurl.com/488uhkhy",
        "approx_images": 2800,
        "num_classes": 7,
        "classes": [
            "stain",
            "color_issues",
            "cut",
            "baekra",
            "contamination",
            "gray_stitch",
            "selvet",
        ],
        "role": "Primary imbalanced real-factory benchmark (matches IEEE Access 2026)",
        "fetch_hint": "Download from source_url via gdown/browser into data/raw/chenab/<class>/",
    },
    "aitex": {
        "name": "AITEX Fabric Image Database",
        "source_url": "https://www.aitex.es/afid/",
        "kaggle_slug": "nexuswho/aitex-fabric-image-database",
        "approx_images": 245,
        "num_classes": 12,
        "role": "Cross-domain external & open-set defect recognition benchmark",
        "fetch_hint": "kaggle datasets download -d nexuswho/aitex-fabric-image-database -p data/raw/aitex --unzip",
    },
    "tilda": {
        "name": "TILDA-400 Textile Texture Inspection Dataset",
        "source_url": "https://www.kaggle.com/datasets/angelolmg/tilda-400",
        "kaggle_slug": "angelolmg/tilda-400",
        "approx_images": 400,
        "num_classes": 5,
        "role": "Cross-domain patterned/textured fabric generalization benchmark",
        "fetch_hint": "kaggle datasets download -d angelolmg/tilda-400 -p data/raw/tilda --unzip",
    },
    "mvtec_textile": {
        "name": "MVTec AD (Carpet, Grid, Leather subsets)",
        "source_url": "https://www.mvtec.com/company/research/datasets/mvtec-ad",
        "approx_images": 1100,
        "num_classes": 3,
        "role": "Pixel-mask XAI localization IoU & anomaly detection benchmark",
        "fetch_hint": "Download official MVTec AD archive into data/raw/mvtec_textile/",
    },
}


SYNTHETIC_CLASS_NAMES: List[str] = [
    "stain",          # 0 - majority
    "color_issues",   # 1
    "cut",            # 2
    "baekra",         # 3
    "contamination",  # 4
    "gray_stitch",    # 5 - minority
    "selvet",         # 6 - minority
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_deterministic_splits(
    image_paths: Sequence[str],
    labels: Sequence[int],
    dataset_name: str,
    out_dir: str | Path,
    seed: int = 42,
    n_folds: int = 5,
    n_unknown_per_split: int = 2,
    n_fscil_episodes: int = 5,
) -> Dict[str, Path]:
    """Generate deterministic, leak-free split manifests for all evaluation tracks."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths = [str(p) for p in image_paths]
    y = np.asarray(labels, dtype=np.int64)
    classes = sorted(np.unique(y).tolist())
    rng = np.random.default_rng(int(seed))

    # 1. Closed-set stratified K-fold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    folds = []
    for f_idx, (tr, te) in enumerate(skf.split(np.arange(len(y)), y)):
        folds.append({"fold": f_idx, "train_idx": tr.tolist(), "val_idx": te.tolist()})

    closed_manifest = {
        "dataset": dataset_name,
        "seed": int(seed),
        "num_samples": len(y),
        "classes": classes,
        "folds": folds,
        "manifest_sha256": _sha256_text(json.dumps(folds)),
    }
    closed_file = out_path / f"{dataset_name}_closed_{n_folds}fold.json"
    closed_file.write_text(json.dumps(closed_manifest, indent=2), encoding="utf-8")

    # 2. Open-set partitions (hold out n_unknown_per_split classes as unknown)
    os_splits = []
    k_unk = min(n_unknown_per_split, max(1, len(classes) - 2))
    for s_idx in range(3):
        unk = sorted(rng.choice(classes, size=k_unk, replace=False).tolist())
        known = [c for c in classes if c not in unk]
        os_splits.append({"split": s_idx, "known_classes": known, "unknown_classes": unk})
    os_manifest = {
        "dataset": dataset_name,
        "seed": int(seed),
        "splits": os_splits,
        "manifest_sha256": _sha256_text(json.dumps(os_splits)),
    }
    os_file = out_path / f"{dataset_name}_openset_3splits.json"
    os_file.write_text(json.dumps(os_manifest, indent=2), encoding="utf-8")

    # 3. Few-Shot Class-Incremental episodes
    episodes = []
    for e_idx in range(n_fscil_episodes):
        novel = sorted(rng.choice(classes, size=k_unk, replace=False).tolist())
        base = [c for c in classes if c not in novel]
        episodes.append({"episode": e_idx, "base_classes": base, "novel_classes": novel})
    fscil_manifest = {
        "dataset": dataset_name,
        "seed": int(seed),
        "episodes": episodes,
        "manifest_sha256": _sha256_text(json.dumps(episodes)),
    }
    fscil_file = out_path / f"{dataset_name}_fscil_{n_fscil_episodes}ep.json"
    fscil_file.write_text(json.dumps(fscil_manifest, indent=2), encoding="utf-8")

    return {"closed": closed_file, "openset": os_file, "fscil": fscil_file}


def apply_factory_degradation(
    images: torch.Tensor,
    mode: str = "clean",
    gamma: float = 0.35,
    noise_std: float = 0.03,
    blur_kernel_size: int = 7,
    seed: int = 42,
) -> torch.Tensor:
    """Apply reproducible industrial imaging degradations to [B, 3, H, W] in [0, 1].

    Modes: "clean", "low_light", "motion_blur", "combined".
    """
    if mode == "clean":
        return images.clamp(0.0, 1.0)
    if mode not in ("low_light", "motion_blur", "combined"):
        raise ValueError(f"Unsupported degradation mode: {mode}")

    out = images.clamp(0.0, 1.0).clone()
    gen = torch.Generator(device=out.device).manual_seed(int(seed))

    if mode in ("motion_blur", "combined"):
        k = int(blur_kernel_size)
        if k % 2 == 0:
            k += 1
        kernel_1d = torch.ones(1, 1, 1, k, device=out.device, dtype=out.dtype) / float(k)
        kernel = kernel_1d.expand(out.shape[1], 1, 1, k).contiguous()
        pad = k // 2
        out = F.pad(out, (pad, pad, 0, 0), mode="reflect")
        out = F.conv2d(out, kernel, groups=out.shape[1])

    if mode in ("low_light", "combined"):
        # Inverse gamma darkening simulates severe factory under-exposure
        out = torch.pow(out.clamp_min(1e-6), 1.0 / max(gamma, 1e-3))
        noise = torch.randn(out.shape, generator=gen, device=out.device, dtype=out.dtype) * noise_std
        out = (out + noise).clamp(0.0, 1.0)

    return out


def create_synthetic_textile_benchmark(
    seed: int = 42,
    img_size: int = 64,
    class_counts: Sequence[int] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Dict[str, Any]]:
    """Generate a procedural imbalanced 7-class woven textile dataset for CPU smoke tests.

    Mimics Chenab Textile's severe imbalance (majority `stain` ~35-45%, minority
    `gray_stitch` & `selvet` ~6-8%) and distinct spatial + frequency defect signatures:
      0 stain:         dark smooth oval blotch
      1 color_issues:  hue/channel-imbalanced rectangular band
      2 cut:           sharp diagonal bright/dark slit with frayed edge
      3 baekra:        misaligned localized warp/weft ripple
      4 contamination: high-contrast speckled foreign lint cluster
      5 gray_stitch:   subtle thin horizontal stitching line disrupting weft freq
      6 selvet:        thick high-contrast vertical fold/band along selvedge
    """
    counts = (
        list(class_counts)
        if class_counts is not None
        else [140, 65, 55, 50, 45, 28, 25]  # total 408 imbalanced patches
    )
    assert len(counts) == 7
    rng = np.random.default_rng(int(seed))
    h = w = int(img_size)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    imgs: List[np.ndarray] = []
    labels: List[int] = []

    for cls_idx, n_samples in enumerate(counts):
        for _ in range(int(n_samples)):
            # Periodic woven base fabric with slight random frequency, phase, and tint
            freq_x = rng.uniform(0.55, 0.90)
            freq_y = rng.uniform(0.55, 0.90)
            phase_x = rng.uniform(0, 2 * np.pi)
            phase_y = rng.uniform(0, 2 * np.pi)
            base_color = rng.uniform(0.42, 0.68, size=(3, 1, 1)).astype(np.float32)

            warp = 0.08 * np.sin(freq_x * xx + phase_x)
            weft = 0.08 * np.sin(freq_y * yy + phase_y)
            weave = warp + weft + 0.03 * rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
            img = np.clip(base_color + weave[None, :, :], 0.0, 1.0)

            cx = rng.uniform(0.25 * w, 0.75 * w)
            cy = rng.uniform(0.25 * h, 0.75 * h)

            if cls_idx == 0:  # stain — smooth dark oval blotch
                rx, ry = rng.uniform(7, 13), rng.uniform(6, 12)
                blob = np.exp(-0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
                tint = np.array([0.38, 0.30, 0.18], dtype=np.float32)[:, None, None]
                img = img * (1.0 - 0.75 * blob[None]) + tint * (0.25 * blob[None])

            elif cls_idx == 1:  # color_issues — strong channel color shift band
                band_w = rng.uniform(10, 18)
                mask = (np.abs(yy - cy) < band_w / 2.0).astype(np.float32)
                shift = rng.choice(
                    [np.array([0.28, -0.18, -0.15]), np.array([-0.15, 0.25, -0.18]), np.array([-0.18, -0.12, 0.30])]
                ).astype(np.float32)[:, None, None]
                img = np.clip(img + shift * mask[None], 0.0, 1.0)

            elif cls_idx == 2:  # cut — sharp diagonal slit
                ang = rng.uniform(-0.7, 0.7)
                dist = np.abs((xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang))
                along = np.abs((xx - cx) * np.cos(ang) - (yy - cy) * np.sin(ang))
                slit = ((dist < 1.3) & (along < rng.uniform(12, 22))).astype(np.float32)
                img = img * (1.0 - 0.92 * slit[None])

            elif cls_idx == 3:  # baekra — localized pitch/frequency ripple distortion
                mask = np.exp(-0.5 * (((xx - cx) / 14.0) ** 2 + ((yy - cy) / 10.0) ** 2))
                ripple = 0.24 * np.sin(1.9 * yy + 0.6 * xx) * mask
                img = np.clip(img + ripple[None], 0.0, 1.0)

            elif cls_idx == 4:  # contamination — scattered dark foreign specks
                for _sp in range(rng.integers(5, 11)):
                    sx = rng.uniform(max(4, cx - 12), min(w - 4, cx + 12))
                    sy = rng.uniform(max(4, cy - 12), min(h - 4, cy + 12))
                    rad = rng.uniform(1.2, 2.8)
                    speck = (((xx - sx) ** 2 + (yy - sy) ** 2) <= rad ** 2).astype(np.float32)
                    col = rng.uniform(0.02, 0.15, size=(3, 1, 1)).astype(np.float32)
                    img = img * (1.0 - speck[None]) + col * speck[None]

            elif cls_idx == 5:  # gray_stitch — thin dashed horizontal stitching disruption
                y_line = rng.uniform(0.2 * h, 0.8 * h)
                dashes = (np.sin(0.8 * xx + phase_x) > 0.0).astype(np.float32)
                line_mask = ((np.abs(yy - y_line) < 1.4) * dashes).astype(np.float32)
                # Also introduce subtle high-freq weft beat across full row
                weft_err = 0.22 * np.sin(2.4 * xx) * (np.abs(yy - y_line) < 4.0).astype(np.float32)
                img = np.clip(img + weft_err[None], 0.0, 1.0)
                img = img * (1.0 - 0.65 * line_mask[None]) + 0.85 * line_mask[None]

            elif cls_idx == 6:  # selvet — strong vertical edge fold / density bar
                x_bar = rng.choice([rng.uniform(4, 14), rng.uniform(w - 14, w - 4)])
                bar_mask = (np.abs(xx - x_bar) < 3.5).astype(np.float32)
                grad = 0.30 * np.sin(1.6 * xx) * (np.abs(xx - x_bar) < 6.0).astype(np.float32)
                img = np.clip(img + grad[None] - 0.35 * bar_mask[None], 0.0, 1.0)

            imgs.append(np.clip(img, 0.0, 1.0))
            labels.append(cls_idx)

    x_tensor = torch.from_numpy(np.stack(imgs, axis=0)).float()
    y_tensor = torch.tensor(labels, dtype=torch.long)
    meta = {
        "dataset": "synthetic_textile_cpu_smoke",
        "is_synthetic_cpu_smoke": True,
        "img_size": img_size,
        "class_names": SYNTHETIC_CLASS_NAMES,
        "class_counts": counts,
        "seed": int(seed),
    }
    return x_tensor, y_tensor, list(SYNTHETIC_CLASS_NAMES), meta


def _parse_yolo_data_yaml(yaml_path: Path) -> List[str]:
    """Pure-Python parser for YOLOv8 data.yaml class names (no PyYAML required)."""
    import ast
    import re

    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # Format 1: inline list -> names: ['a', 'b', ...]
    for line in lines:
        m = re.match(r"^\s*names\s*:\s*(\[.*\])\s*$", line)
        if m:
            parsed = ast.literal_eval(m.group(1))
            return [str(x).strip() for x in parsed]

    # Format 2: YAML mapping -> names:\n  0: a\n  1: b  OR list items -> - a
    names_map: Dict[int, str] = {}
    names_list: List[str] = []
    in_names = False
    for line in lines:
        if re.match(r"^\s*names\s*:\s*$", line):
            in_names = True
            continue
        if in_names:
            if not line.strip() or line.strip().startswith("#"):
                continue
            if not line.startswith((" ", "\t")):
                break
            m_kv = re.match(r"^\s*(\d+)\s*:\s*['\"]?(.+?)['\"]?\s*$", line)
            if m_kv:
                names_map[int(m_kv.group(1))] = m_kv.group(2).strip()
                continue
            m_li = re.match(r"^\s*-\s*['\"]?(.+?)['\"]?\s*$", line)
            if m_li:
                names_list.append(m_li.group(1).strip())
                continue
            break

    if names_map:
        return [names_map[k] for k in sorted(names_map.keys())]
    if names_list:
        return names_list
    raise ValueError(f"Could not parse class names from {yaml_path}")


def _find_yolo_root(root: Path) -> Optional[Path]:
    """Return directory containing data.yaml (checking root and 1 level deep)."""
    if (root / "data.yaml").is_file():
        return root
    try:
        sub_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    except OSError:
        return None
    for sd in sub_dirs:
        if (sd / "data.yaml").is_file():
            return sd
    return None


def _parse_yolo_label_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    """Parse one YOLO box (5 cols) or polygon segmentation (>5 cols) line."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        cx, cy, w, h = vals
    else:
        # Polygon segmentation: x1 y1 x2 y2 ... -> convert to enclosing bbox
        xs = vals[0::2]
        ys = vals[1::2]
        if not xs or not ys:
            return None
        x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
        y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
    return (cls_id, float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0)), float(np.clip(w, 0.0, 1.0)), float(np.clip(h, 0.0, 1.0)))


def load_yolov8_classification_dataset(
    root_dir: str | Path,
) -> Tuple[List[str], List[int], List[str], List[List[Tuple[int, float, float, float, float]]], Dict[str, Any]]:
    """Load a YOLOv8 detection/segmentation dataset for classification + XAI bbox eval.

    - Auto-drills 1 level down if `data.yaml` lives inside a wrapper subfolder.
    - Reads splits in ('train', 'valid', 'val', 'test').
    - Skips empty-label (0-box) images while recording audit counts.
    - Picks each image's primary label from the **largest bounding-box area** (w * h)
      while keeping ALL boxes for downstream bounding-box XAI evaluation.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    yolo_root = _find_yolo_root(root)
    if yolo_root is None:
        raise FileNotFoundError(f"No data.yaml found in {root} or its immediate subdirectories")

    class_names = _parse_yolo_data_yaml(yolo_root / "data.yaml")
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

    paths: List[str] = []
    labels: List[int] = []
    bboxes_all: List[List[Tuple[int, float, float, float, float]]] = []
    split_tags: List[str] = []

    num_empty = 0
    num_multiclass = 0
    split_counts: Dict[str, int] = {}

    for split_name in ("train", "valid", "val", "test"):
        img_dir = yolo_root / split_name / "images"
        lbl_dir = yolo_root / split_name / "labels"
        if not img_dir.is_dir():
            continue
        img_files = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
        kept = 0
        norm_split = "valid" if split_name == "val" else split_name
        for img_p in img_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                num_empty += 1
                continue
            boxes: List[Tuple[int, float, float, float, float]] = []
            for ln in lbl_p.read_text(encoding="utf-8", errors="replace").splitlines():
                parsed = _parse_yolo_label_line(ln)
                if parsed is not None and 0 <= parsed[0] < len(class_names):
                    boxes.append(parsed)
            if not boxes:
                num_empty += 1
                continue
            if len({b[0] for b in boxes}) > 1:
                num_multiclass += 1
            # Deterministic primary class: box with largest normalized area (w * h)
            primary_box = max(boxes, key=lambda b: (b[3] * b[4], -b[0]))
            paths.append(str(img_p))
            labels.append(int(primary_box[0]))
            bboxes_all.append(boxes)
            split_tags.append(norm_split)
            kept += 1
        split_counts[norm_split] = kept

    meta: Dict[str, Any] = {
        "format": "yolov8",
        "resolved_root": str(yolo_root),
        "num_labeled": len(paths),
        "num_empty_skipped": num_empty,
        "num_multiclass_images": num_multiclass,
        "split_counts": split_counts,
        "official_split_tags": split_tags,
        "class_counts": [int(sum(1 for y in labels if y == c)) for c in range(len(class_names))],
    }
    return paths, labels, class_names, bboxes_all, meta


_IGNORED_CLASS_DIRS = {
    "mask", "masks", "mask_images", "labels", "annotations", "gt", "ground_truth", "__pycache__"
}


def _find_subdir_pair(root: Path, name_a: str, name_b: str) -> Optional[Path]:
    """Find root (or 1 level deep) containing both directories name_a and name_b."""
    if (root / name_a).is_dir() and (root / name_b).is_dir():
        return root
    try:
        subs = sorted([d for d in root.iterdir() if d.is_dir()])
    except OSError:
        return None
    for sd in subs:
        if (sd / name_a).is_dir() and (sd / name_b).is_dir():
            return sd
    return None


def _load_aitex_dataset(
    root: Path,
    min_code_count: int = 8,
    min_other_count: int = 6,
) -> Tuple[List[str], List[int], List[str], None, Dict[str, Any]]:
    """Load Kaggle AITEX layout (`Defect_images/` + `NODefect_images/`; ignores `Mask_images/`)."""
    import re
    from collections import Counter

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    no_def_dir = root / "NODefect_images"
    def_dir = root / "Defect_images"

    normal_files = sorted([p for p in no_def_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    defect_files = sorted([p for p in def_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])

    code_re = re.compile(r"^\d+_(\d+)_\d+")
    parsed_defects: List[Tuple[Path, str]] = []
    for p in defect_files:
        m = code_re.match(p.stem)
        code = m.group(1) if m else "unk"
        parsed_defects.append((p, code))

    code_counts = Counter(c for _, c in parsed_defects)
    keep_codes = sorted([c for c, cnt in code_counts.items() if cnt >= min_code_count])
    rare_count = sum(cnt for c, cnt in code_counts.items() if c not in keep_codes)

    paths: List[str] = []
    labels: List[int] = []

    if len(keep_codes) == 0:
        # Fallback: binary normal vs defect
        class_names = ["normal", "defect"]
        for p in normal_files:
            paths.append(str(p)); labels.append(0)
        for p, _ in parsed_defects:
            paths.append(str(p)); labels.append(1)
    else:
        class_names = ["normal"] + [f"defect_{c}" for c in keep_codes]
        use_other = rare_count >= min_other_count
        if use_other:
            class_names.append("other_defect")
        code_to_id = {c: i + 1 for i, c in enumerate(keep_codes)}
        other_id = len(class_names) - 1 if use_other else None

        for p in normal_files:
            paths.append(str(p)); labels.append(0)
        for p, c in parsed_defects:
            if c in code_to_id:
                paths.append(str(p)); labels.append(code_to_id[c])
            elif other_id is not None:
                paths.append(str(p)); labels.append(other_id)

    meta: Dict[str, Any] = {
        "format": "aitex",
        "resolved_root": str(root),
        "num_labeled": len(paths),
        "num_empty_skipped": 0,
        "num_multiclass_images": 0,
        "raw_defect_codes": dict(sorted(code_counts.items())),
        "class_counts": [int(sum(1 for y in labels if y == c)) for c in range(len(class_names))],
    }
    return paths, labels, class_names, None, meta


def _load_flat_yolo_dataset(
    root: Path,
    min_class_count: int = 4,
) -> Tuple[List[str], List[int], List[str], List[List[Tuple[int, float, float, float, float]]], Dict[str, Any]]:
    """Load flat YOLO layout (`images/` + `labels/`; ignores `masks/`), e.g., Kaggle TILDA-400."""
    from collections import Counter

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    img_dir = root / "images"
    lbl_dir = root / "labels"

    yaml_names: Optional[List[str]] = None
    if (root / "data.yaml").is_file():
        try:
            yaml_names = _parse_yolo_data_yaml(root / "data.yaml")
        except Exception:
            yaml_names = None

    img_files = sorted([p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    raw_items: List[Tuple[str, str, List[Tuple[int, float, float, float, float]]]] = []
    num_multiclass = 0

    for img_p in img_files:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        boxes: List[Tuple[int, float, float, float, float]] = []
        if lbl_p.is_file():
            for ln in lbl_p.read_text(encoding="utf-8", errors="replace").splitlines():
                parsed = _parse_yolo_label_line(ln)
                if parsed is not None:
                    boxes.append(parsed)
        if not boxes:
            raw_items.append((str(img_p), "normal", []))
        else:
            if len({b[0] for b in boxes}) > 1:
                num_multiclass += 1
            primary_box = max(boxes, key=lambda b: (b[3] * b[4], -b[0]))
            cid = int(primary_box[0])
            cname = yaml_names[cid] if (yaml_names and 0 <= cid < len(yaml_names)) else f"defect_{cid}"
            raw_items.append((str(img_p), cname, boxes))

    counts = Counter(cn for _, cn, _ in raw_items)
    valid_names = sorted([cn for cn, cnt in counts.items() if cnt >= min_class_count])
    if "normal" in valid_names:
        valid_names = ["normal"] + [cn for cn in valid_names if cn != "normal"]
    name_to_id = {cn: i for i, cn in enumerate(valid_names)}

    paths: List[str] = []
    labels: List[int] = []
    bboxes_all: List[List[Tuple[int, float, float, float, float]]] = []
    dropped_rare = 0

    for p_str, cn, boxes in raw_items:
        if cn not in name_to_id:
            dropped_rare += 1
            continue
        paths.append(p_str)
        labels.append(name_to_id[cn])
        bboxes_all.append(boxes)

    meta: Dict[str, Any] = {
        "format": "yolov8_flat",
        "resolved_root": str(root),
        "num_labeled": len(paths),
        "num_empty_skipped": 0,
        "num_dropped_rare_classes": dropped_rare,
        "num_multiclass_images": num_multiclass,
        "class_counts": [int(sum(1 for y in labels if y == c)) for c in range(len(valid_names))],
    }
    return paths, labels, valid_names, bboxes_all, meta


def load_dataset_with_metadata(
    root_dir: str | Path,
) -> Tuple[List[str], List[int], List[str], Optional[List[List[Tuple[int, float, float, float, float]]]], Dict[str, Any]]:
    """Auto-detect split YOLOv8, AITEX, flat YOLO (TILDA-400), or class-folder layout."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    # 1. Split YOLOv8 (data.yaml + train/valid/test)
    if _find_yolo_root(root) is not None:
        paths, labels, class_names, bboxes, meta = load_yolov8_classification_dataset(root)
        return paths, labels, class_names, bboxes, meta

    # 2. AITEX (Defect_images + NODefect_images, ignores Mask_images)
    aitex_root = _find_subdir_pair(root, "Defect_images", "NODefect_images")
    if aitex_root is not None:
        return _load_aitex_dataset(aitex_root)

    # 3. Flat YOLO (images + labels, ignores masks — e.g. Kaggle TILDA-400)
    flat_yolo_root = _find_subdir_pair(root, "images", "labels")
    if flat_yolo_root is not None:
        return _load_flat_yolo_dataset(flat_yolo_root)

    # 4. Generic class-folder layout (strictly ignores masks/labels directories)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    scan_root = root
    class_dirs = sorted(
        [d for d in scan_root.iterdir() if d.is_dir() and d.name.lower() not in _IGNORED_CLASS_DIRS]
    )
    if len(class_dirs) == 1 and not any(p.suffix.lower() in exts for p in class_dirs[0].iterdir() if p.is_file()):
        scan_root = class_dirs[0]
        class_dirs = sorted(
            [d for d in scan_root.iterdir() if d.is_dir() and d.name.lower() not in _IGNORED_CLASS_DIRS]
        )
    if not class_dirs:
        raise ValueError(f"No valid class subdirectories or recognized dataset format found in {root}")

    paths: List[str] = []
    labels: List[int] = []
    class_names: List[str] = []
    for cdir in class_dirs:
        files = sorted([p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
        if not files:
            continue
        class_names.append(cdir.name)
        cid = len(class_names) - 1
        for f in files:
            paths.append(str(f))
            labels.append(cid)

    meta = {
        "format": "image_folder",
        "resolved_root": str(scan_root),
        "num_labeled": len(paths),
        "num_empty_skipped": 0,
        "num_multiclass_images": 0,
        "class_counts": [int(sum(1 for y in labels if y == c)) for c in range(len(class_names))],
    }
    return paths, labels, class_names, None, meta


def load_image_folder_dataset(
    root_dir: str | Path,
    img_size: int = 224,
) -> Tuple[List[str], List[int], List[str]]:
    """Load either a YOLOv8 dataset (auto-detected) or <class_name>/*.{png,jpg,...} folder."""
    paths, labels, class_names, _, _ = load_dataset_with_metadata(root_dir)
    return paths, labels, class_names
