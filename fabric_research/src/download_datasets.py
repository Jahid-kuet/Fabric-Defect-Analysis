"""CLI helper to inspect, download, verify, and split public fabric defect datasets.

Strictly uses legal open-access sources (Chenab Textile, AITEX, TILDA-400, MVTec AD).
Intended for running on the GPU machine (or Kaggle/Colab) when ready for full training.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets_registry import (
    DATASET_CATALOG,
    build_deterministic_splits,
    load_image_folder_dataset,
)


def print_catalog() -> None:
    print("=== Legal Open-Access Fabric Defect Dataset Registry ===")
    for key, info in DATASET_CATALOG.items():
        print(f"\n[{key}] {info['name']}")
        print(f"  URL:     {info['source_url']}")
        print(f"  Size:    ~{info['approx_images']} images, {info['num_classes']} classes")
        print(f"  Role:    {info['role']}")
        print(f"  Command: {info['fetch_hint']}")


def try_kaggle_download(slug: str, dest: Path) -> bool:
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        print("  [SKIP] `kaggle` CLI not installed. Install with: pip install kaggle")
        return False
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [kaggle_bin, "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"]
    print("  Running:", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    return res.returncode == 0


def verify_and_split(dataset_key: str, raw_root: Path, splits_root: Path) -> None:
    target = raw_root / dataset_key
    if not target.exists():
        print(f"  [MISSING] {target} not found yet.")
        print(f"  Hint: {DATASET_CATALOG[dataset_key]['fetch_hint']}")
        return
    paths, labels, class_names = load_image_folder_dataset(target)
    print(f"  [OK] {dataset_key}: {len(paths)} images across {len(class_names)} classes: {class_names}")
    manifests = build_deterministic_splits(paths, labels, dataset_key, splits_root)
    for k, p in manifests.items():
        print(f"       split ({k}) -> {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download / verify public fabric defect datasets.")
    parser.add_argument("--dataset", choices=["list", "chenab", "aitex", "tilda", "mvtec_textile", "all"], default="list")
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "raw"))
    parser.add_argument("--splits", type=str, default=str(ROOT / "data" / "splits"))
    parser.add_argument("--verify", action="store_true", help="Verify downloaded folders and generate split JSONs.")
    args = parser.parse_args()

    if args.dataset == "list":
        print_catalog()
        return

    raw_root = Path(args.out)
    splits_root = Path(args.splits)
    keys = list(DATASET_CATALOG.keys()) if args.dataset == "all" else [args.dataset]

    for key in keys:
        if args.verify:
            verify_and_split(key, raw_root, splits_root)
        else:
            info = DATASET_CATALOG[key]
            print(f"\n--- {key}: {info['name']} ---")
            if "kaggle_slug" in info:
                ok = try_kaggle_download(info["kaggle_slug"], raw_root / key)
                if not ok:
                    print(f"  Manual command: {info['fetch_hint']}")
            else:
                print(f"  Manual / gdown fetch required: {info['fetch_hint']}")


if __name__ == "__main__":
    main()
