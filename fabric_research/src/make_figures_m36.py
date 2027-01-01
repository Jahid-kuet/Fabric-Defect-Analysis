"""Publication-quality 300-DPI figure generator for Milestones 3-6 (fig8-fig11)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#E05A47",
    "amber": "#D99100",
    "slate": "#5B6770",
    "purple": "#6B4C9A",
    "green": "#2E8B57",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def _sub(data: Dict[str, Any]) -> str:
    if data.get("is_synthetic_cpu_smoke", False):
        return "[CPU Smoke Verification — Synthetic Procedural Data]"
    return f"Real Dataset: {data['dataset']['dataset']} | Backbone: {data['backbone']}"


def fig8_m3_plasticity(data: Dict[str, Any], out_dir: Path) -> Path:
    fscil = data["m3_plasticity_fscil"]
    shots = list(fscil.keys())
    methods = ["M2_Collapsed_Analytic", "M3_PreAdapter_Balanced", "M3_DualSubspace_VF_Balanced"]
    labels = ["M2 Collapsed", "M3 Pre-Adapter Bal.", "M3 Dual-Subspace VF"]
    colors = [PALETTE["coral"], PALETTE["amber"], PALETTE["teal"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.1))
    x = np.arange(len(shots))
    w = 0.25
    for i, (m, lb, col) in enumerate(zip(methods, labels, colors)):
        ax1.bar(x + (i - 1) * w, [fscil[s][m]["novel_acc_after"] for s in shots], width=w, label=lb, color=col)
        ax2.bar(x + (i - 1) * w, [fscil[s][m]["harmonic_mean"] for s in shots], width=w, label=lb, color=col)
        ax3.bar(x + (i - 1) * w, [fscil[s][m]["forgetting_rate"] for s in shots], width=w, label=lb, color=col)

    ax1.set_title("Novel Class Accuracy (↑)")
    ax2.set_title("Base–Novel Harmonic Mean (↑)")
    ax3.set_title("Forgetting Rate (↓)")
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x); ax.set_xticklabels(shots); ax.set_ylim(0, 1.18)
    ax1.legend(loc="upper center", ncol=1, fontsize=7.5, frameon=False)

    fig.suptitle(f"Milestone 3: Solving Neural Collapse Plasticity Paradox — {_sub(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig8_m3_plasticity_fscil.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig9_m4_selfmusc_vim(data: Dict[str, Any], out_dir: Path) -> Path:
    os_d = data["m4_openset"]
    xai = data.get("m4_xai_bbox", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), gridspec_kw={"width_ratios": [1.5, 1.0]})
    if os_d:
        ms = list(os_d.keys())
        x = np.arange(len(ms))
        w = 0.34
        ax1.bar(x - w / 2, [os_d[m]["auroc"] for m in ms], width=w, label="AUROC (↑)", color=PALETTE["navy"])
        ax1.bar(x + w / 2, [os_d[m]["oscr"] for m in ms], width=w, label="OSCR (↑)", color=PALETTE["teal"])
        ax1.set_xticks(x)
        ax1.set_xticklabels([m.replace("_", "\n") for m in ms], fontsize=7.8)
        ax1.set_ylim(0, 1.18)
        ax1.set_ylabel("Score")
        ax1.set_title("Open-Set: M2 vs. M4 ViM + Patch Isolation")
        ax1.legend(loc="upper center", ncol=2, frameon=False)
    else:
        ax1.text(0.5, 0.5, "Open-set skipped (<3 classes)", ha="center", va="center")

    if xai:
        xm = list(xai.keys())
        x = np.arange(len(xm))
        w = 0.25
        ax2.bar(x - w, [xai[m]["point_acc"] for m in xm], width=w, label="PointAcc", color=PALETTE["coral"])
        ax2.bar(x, [xai[m]["iou_heat"] for m in xm], width=w, label="IoU-Heat", color=PALETTE["navy"])
        ax2.bar(x + w, [xai[m]["relevance_score"] for m in xm], width=w, label="Relevance", color=PALETTE["teal"])
        ax2.set_xticks(x)
        ax2.set_xticklabels([m.replace("_", "\n") for m in xm], fontsize=7.8)
        ax2.set_ylim(0, 1.18)
        ax2.set_title("CAD-Free BBox XAI Localization")
        ax2.legend(loc="upper center", ncol=3, fontsize=7.3, frameon=False)
    else:
        ax2.text(0.5, 0.5, "No GT YOLO boxes in dataset\n(runs on Chenab & TILDA-400 GPU)", ha="center", va="center", fontsize=9)
        ax2.set_title("CAD-Free BBox XAI Localization")
        ax2.set_xticks([]); ax2.set_yticks([])

    fig.suptitle(f"Milestone 4: Self-MuSc Patch XAI & ViM Subspace Open-Set — {_sub(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig9_m4_selfmusc_vim_openset.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig10_m5_restoration_tta(data: Dict[str, Any], out_dir: Path) -> Path:
    deg = data["m5_degradation_tta"]
    dmodes = list(deg.keys())
    methods = ["M2_NoDefense", "M5_PhysicsRestore_Only", "M5_TTA_Only", "M5_PhysicsRestore_plus_TTA"]
    labels = ["No Defense", "Physics Restore", "Online TTA", "Restore + TTA"]
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["navy"], PALETTE["teal"]]
    x = np.arange(len(dmodes))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3))
    for i, (m, lb, col) in enumerate(zip(methods, labels, colors)):
        ax1.bar(x + (i - 1.5) * w, [deg[d][m]["macro_f1"] for d in dmodes], width=w, label=lb, color=col)
        ax2.bar(x + (i - 1.5) * w, [deg[d][m]["ece"] for d in dmodes], width=w, label=lb, color=col)

    ax1.set_title("Degradation Macro-F1 (↑)")
    ax2.set_title("Calibration Error ECE (↓)")
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("_", "\n").title() for d in dmodes])
    ax1.set_ylim(0, 1.18)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=False)
    lat = data["m5_restorer_latency"]["ms_per_image"]
    fig.suptitle(f"Milestone 5: Spectral Restoration ({lat:.1f} ms/img) & Online TTA — {_sub(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig10_m5_restoration_tta.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig11_m6_conformal_triage(data: Dict[str, Any], out_dir: Path) -> Path:
    sweep = data["m6_logit_adj_and_conformal"]["conformal_sweep"]
    alphas = [r["alpha"] for r in sweep]
    targets = [r["target_coverage"] for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    ax1.plot(targets, [r["marginal"]["worst_class_coverage"] for r in sweep], marker="o", linewidth=2.0, color=PALETTE["coral"], label="Marginal CP Worst-Class")
    ax1.plot(targets, [r["mondrian"]["worst_class_coverage"] for r in sweep], marker="s", linewidth=2.3, color=PALETTE["teal"], label="Mondrian CP Worst-Class")
    ax1.plot(targets, targets, linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Nominal Target (1−α)")
    ax1.set_xlabel("Nominal Target Coverage (1 − α)")
    ax1.set_ylabel("Worst-Class Coverage (↑)")
    ax1.set_ylim(0.0, 1.06)
    ax1.set_title("Class-Conditional Coverage Guarantee")
    ax1.legend(loc="lower right")

    x = np.arange(len(alphas))
    w = 0.34
    auto_res = [r["mondrian"]["auto_resolved_rate"] * 100.0 for r in sweep]
    human_esc = [r["mondrian"]["human_escalation_rate"] * 100.0 for r in sweep]
    ax2.bar(x, auto_res, width=0.5, color=PALETTE["teal"], label="Auto-Resolved (QA Saved %)")
    ax2.bar(x, human_esc, width=0.5, bottom=auto_res, color=PALETTE["amber"], label="Human QA Escalated %")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"α={a:.2f}" for a in alphas])
    ax2.set_ylabel("Share of Inspected Patches (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("Mondrian 3-Way Factory QA Triage")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=False)

    fig.suptitle(f"Milestone 6: Logit-Adjusted Mondrian Conformal Triage — {_sub(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig11_m6_conformal_triage.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_m36_figures(summary_path: Path, out_dir: Path) -> List[Path]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        fig8_m3_plasticity(data, out_dir),
        fig9_m4_selfmusc_vim(data, out_dir),
        fig10_m5_restoration_tta(data, out_dir),
        fig11_m6_conformal_triage(data, out_dir),
    ]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate M3-M6 300-DPI figures (fig8-fig11).")
    parser.add_argument("--summary", type=str, default=str(root / "results" / "m36_summary_cpu_smoke.json"))
    parser.add_argument("--out", type=str, default=str(root / "figures"))
    args = parser.parse_args()

    for p in generate_m36_figures(Path(args.summary), Path(args.out)):
        print(f"Saved figure -> {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
