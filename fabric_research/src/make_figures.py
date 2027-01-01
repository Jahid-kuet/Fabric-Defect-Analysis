"""Publication-quality 300-DPI figure generator for FreqProto-OW.

Automatically stamps `[CPU Smoke Verification — Synthetic Data]` on subtitles when
plotting a `cpu_smoke` JSON summary, and removes it automatically for real GPU runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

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
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def _subtitle(data: Dict[str, Any]) -> str:
    if data.get("is_synthetic_cpu_smoke", False):
        return "[CPU Smoke Verification — Synthetic Procedural Data]"
    return f"Real Dataset: {data['dataset']['dataset']} | Backbone: {data['backbone']}"


def fig1_ablation(data: Dict[str, Any], out_dir: Path) -> Path:
    t1 = data["track1_closed_set_ablation"]
    labels_short = {
        "Baseline_CE_Linear": "CE Linear",
        "Baseline_FixedT_Contrastive": "Fixed-T\nContrastive",
        "FreqProto_SpatialOnly": "Spatial-Only\nAdapt-τ ETF",
        "FreqProto_FixedT_ETF": "Dual FFT\nFixed-T ETF",
        "FreqProto_OW_Full": "FreqProto-OW\n(Full)",
    }
    keys = list(t1.keys())
    x = np.arange(len(keys))
    w = 0.26

    macro_f1 = [t1[k]["macro_f1_mean"] for k in keys]
    min_f1 = [t1[k]["minority_f1_mean"] for k in keys]
    ece = [t1[k]["ece_mean"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0]})
    b1 = ax1.bar(x - w / 2, macro_f1, width=w, label="Macro-F1", color=PALETTE["navy"])
    b2 = ax1.bar(x + w / 2, min_f1, width=w, label="Minority-Class F1", color=PALETTE["teal"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels_short.get(k, k) for k in keys], fontsize=8.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("F1 Score")
    ax1.set_title("Closed-Set & Minority-Class Ablation")
    ax1.legend(loc="lower right")

    bars_e = ax2.bar(x, ece, color=[PALETTE["slate"]] * (len(keys) - 1) + [PALETTE["coral"]])
    ece_max = max(ece) if ece else 0.1
    ax2.set_ylim(0, ece_max * 1.25)
    for bar in bars_e:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + ece_max * 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"M{i+1}" for i in range(len(keys))], fontsize=9)
    ax2.set_ylabel("Expected Calibration Error (↓)")
    ax2.set_title("Calibration Error (ECE)")

    fig.suptitle(f"FreqProto-OW Track 1 — {_subtitle(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig1_ablation_closed_set.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_openset(data: Dict[str, Any], out_dir: Path) -> Path:
    t2 = data["track2_openset_recognition"]
    curves = data["track2_oscr_curves"]
    colors = {
        "MSP": PALETTE["slate"],
        "Energy": PALETTE["amber"],
        "Mahalanobis": PALETTE["teal"],
        "FreqProto_OW_EVT": PALETTE["coral"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for name, cdata in curves.items():
        ax1.plot(
            cdata["fpr"], cdata["ccr"],
            label=f"{name} (OSCR={cdata['oscr']:.3f})",
            color=colors.get(name, PALETTE["navy"]),
            linewidth=2.3 if name == "FreqProto_OW_EVT" else 1.7,
        )
    ax1.set_xlabel("False Positive Rate on Unknowns (FPR)")
    ax1.set_ylabel("Correct Classification Rate on Knowns (CCR)")
    ax1.set_title("Open-Set Classification Rate (OSCR) Curve")
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.02)
    ax1.legend(loc="lower right")

    methods = list(t2.keys())
    x = np.arange(len(methods))
    w = 0.25
    ax2.bar(x - w, [t2[m]["auroc"] for m in methods], width=w, label="AUROC", color=PALETTE["navy"])
    ax2.bar(x, [t2[m]["oscr"] for m in methods], width=w, label="OSCR", color=PALETTE["teal"])
    ax2.bar(x + w, [t2[m]["h_score"] for m in methods], width=w, label="H-Score", color=PALETTE["coral"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=8.3)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Score (↑)")
    ax2.set_title("Open-Set Metrics (Mean Across 3 Partitions)")
    ax2.legend(loc="lower right")

    fig.suptitle(f"FreqProto-OW Track 2 — {_subtitle(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig2_openset_oscr_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_continual(data: Dict[str, Any], out_dir: Path) -> Path:
    t3 = data["track3_continual_fscil"]
    shots = list(t3.keys())
    methods = ["Naive_FineTune", "Frozen_Prototype_Mean", "FreqProto_Analytic_FSCIL"]
    colors = {
        "Naive_FineTune": PALETTE["coral"],
        "Frozen_Prototype_Mean": PALETTE["slate"],
        "FreqProto_Analytic_FSCIL": PALETTE["teal"],
    }
    x = np.arange(len(shots))
    w = 0.26

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.0))
    for i, m in enumerate(methods):
        offset = (i - 1) * w
        ax1.bar(x + offset, [t3[s][m]["base_acc_after"] for s in shots], width=w, label=m.replace("_", " "), color=colors[m])
        ax2.bar(x + offset, [t3[s][m]["novel_acc_after"] for s in shots], width=w, label=m.replace("_", " "), color=colors[m])
        ax3.bar(x + offset, [t3[s][m]["forgetting_rate"] for s in shots], width=w, label=m.replace("_", " "), color=colors[m])

    ax1.set_title("Base Class Accuracy After Update (↑)")
    ax2.set_title("Novel Class Accuracy (↑)")
    ax3.set_title("Catastrophic Forgetting Rate (↓)")
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x)
        ax.set_xticklabels(shots)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Ratio")
    ax1.legend(loc="lower center", fontsize=7.5)

    fig.suptitle(f"FreqProto-OW Track 3: Replay-Free FSCIL — {_subtitle(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig3_continual_fscil_forgetting.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_degradation_and_cost(data: Dict[str, Any], out_dir: Path) -> Path:
    deg = data["track4_degradation_robustness"]
    cc = data["track4_rmg_cost_curve"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    dkeys = list(deg.keys())
    x = np.arange(len(dkeys))
    w = 0.34
    ax1.bar(x - w / 2, [deg[k]["macro_f1"] for k in dkeys], width=w, label="Macro-F1", color=PALETTE["navy"])
    ax1.bar(x + w / 2, [deg[k]["minority_f1"] for k in dkeys], width=w, label="Minority-F1", color=PALETTE["amber"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([k.replace("_", "\n").title() for k in dkeys])
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("F1 Score")
    ax1.set_title("Factory Degradation Robustness")
    ax1.legend(loc="lower left")

    ratios = [r["cost_ratio_fn_fp"] for r in cc]
    c_bayes = [r["cost_sensitive"]["cost_per_100"] for r in cc]
    c_arg = [r["standard_argmax"]["cost_per_100"] for r in cc]
    ax2.plot(ratios, c_arg, marker="o", linewidth=2.0, color=PALETTE["coral"], label="Standard argmax")
    ax2.plot(ratios, c_bayes, marker="s", linewidth=2.2, color=PALETTE["teal"], label="Bayes cost-sensitive rule")
    ax2.set_xlabel("Cost Ratio  $C_{FN} / C_{FP}$")
    ax2.set_ylabel("Inspection Cost per 100 Patches (↓)")
    ax2.set_title("RMG Asymmetric Inspection Cost Curve")
    ax2.legend(loc="upper left")

    fig.suptitle(f"FreqProto-OW Track 4 — {_subtitle(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig4_degradation_and_cost_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_temp_and_gates(data: Dict[str, Any], out_dir: Path) -> Path:
    names = data["dataset"]["class_names"]
    counts = data["dataset"]["class_counts"]
    full = data["track1_closed_set_ablation"]["FreqProto_OW_Full"]
    temps = full["class_temps"]
    gates_map = full["per_class_spatial_gate"]
    gate_vals = [gates_map.get(c, full["mean_spatial_gate"]) for c in names]

    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax1_t = ax1.twinx()
    ax1.bar(x, counts, color=PALETTE["slate"], alpha=0.55, label="Class Count ($n_c$)")
    ax1_t.plot(x, temps, color=PALETTE["coral"], marker="o", linewidth=2.2, label="Adaptive $\\tau_c$")
    ax1_t.axhline(0.10, color=PALETTE["navy"], linestyle="--", linewidth=1.2, label="Fixed $\\tau_0 = 0.10$")
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax1.set_ylabel("Sample Count ($n_c$)")
    ax1_t.set_ylabel("Temperature ($\\tau_c$)")
    ax1.set_title("Class-Frequency-Adaptive Temperature")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    sp_w = np.array(gate_vals)
    fr_w = 1.0 - sp_w
    ax2.bar(x, sp_w, color=PALETTE["navy"], label="Spatial Branch ($g$)")
    ax2.bar(x, fr_w, bottom=sp_w, color=PALETTE["teal"], label="2D-FFT Freq Branch ($1-g$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Mean Gate Weight")
    ax2.set_title("Learned Cross-Gated Modality Balance")
    ax2.legend(loc="lower right")

    fig.suptitle(f"FreqProto-OW Internal Mechanisms — {_subtitle(data)}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig5_adaptive_temp_and_gates.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig6_fft_and_xai(data: Dict[str, Any], out_dir: Path, results_dir: Path) -> Path:
    npz_path = results_dir / data["xai_samples_file"]
    arr = np.load(npz_path, allow_pickle=True)
    imgs = arr["images"]
    specs = arr["spectra"]
    hms = arr["heatmaps"]
    true_l = arr["true_labels"]
    pred_l = arr["pred_labels"]
    cnames = arr["class_names"]

    n_rows = len(imgs)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9.2, 2.9 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r in range(n_rows):
        im_hwc = np.transpose(imgs[r], (1, 2, 0))
        axes[r, 0].imshow(np.clip(im_hwc, 0, 1))
        axes[r, 0].set_title(f"Input: {cnames[int(true_l[r])]}")
        axes[r, 1].imshow(specs[r], cmap="magma")
        axes[r, 1].set_title("2D-FFT Log-Magnitude Spectrum")
        axes[r, 2].imshow(np.clip(im_hwc, 0, 1))
        axes[r, 2].imshow(hms[r], cmap="jet", alpha=0.45)
        axes[r, 2].set_title(f"Patch XAI (pred: {cnames[int(pred_l[r])]})")
        for c in range(3):
            axes[r, c].axis("off")

    fig.suptitle(f"FreqProto-OW Spectral & Patch-Token XAI — {_subtitle(data)}", fontsize=11, y=1.01)
    fig.tight_layout()
    out = out_dir / "fig6_fft_and_patch_xai.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig7_cross_domain_and_simclr(cd_data: Dict[str, Any], out_dir: Path) -> Path:
    audit = cd_data["simclr_temperature_audit"]
    cd = cd_data["cross_domain_few_shot"]
    sub = (
        "[CPU Smoke Verification — Synthetic Procedural Data]"
        if cd_data.get("is_synthetic_cpu_smoke", False)
        else f"{cd_data['source_dataset']['dataset']} → {cd_data['target_dataset']['dataset']} | SimCLR: {cd_data['simclr_encoder']}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35))

    # Left: SimCLR T=0.1 vs T=0.8 vs FreqProto-OW
    a_keys = list(audit.keys())
    x1 = np.arange(len(a_keys))
    w1 = 0.25
    ax1.bar(x1 - w1, [audit[k]["macro_f1"] for k in a_keys], width=w1, label="Macro-F1 (↑)", color=PALETTE["navy"])
    ax1.bar(x1, [audit[k]["minority_f1"] for k in a_keys], width=w1, label="Minority-F1 (↑)", color=PALETTE["teal"])
    ax1.bar(x1 + w1, [audit[k]["ece"] for k in a_keys], width=w1, label="ECE (↓)", color=PALETTE["coral"])
    for idx, k in enumerate(a_keys):
        ax1.text(idx - w1, audit[k]["macro_f1"] + 0.015, f"{audit[k]['macro_f1']:.2f}", ha="center", fontsize=7)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([k.replace("_", "\n") for k in a_keys], fontsize=8)
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Score / Error")
    ax1.set_title("SimCLR Temperature Audit vs. FreqProto-OW")
    ax1.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=False)

    # Right: Cross-Domain Few-Shot Adaptation (H5)
    shots = list(cd.keys())
    x2 = np.arange(len(shots))
    w2 = 0.25
    m_colors = {
        "Target_Only_Linear": PALETTE["slate"],
        "SimCLR_Source_Transfer": PALETTE["amber"],
        "FreqProto_ZeroRetrain_Analytic": PALETTE["teal"],
    }
    m_labels = {
        "Target_Only_Linear": "Target-Only Linear",
        "SimCLR_Source_Transfer": "SimCLR Source Transfer",
        "FreqProto_ZeroRetrain_Analytic": "FreqProto-OW Analytic (Zero-Retrain)",
    }
    for i, m in enumerate(m_colors):
        means = [cd[s][m]["macro_f1_mean"] for s in shots]
        stds = [cd[s][m]["macro_f1_std"] for s in shots]
        ax2.bar(
            x2 + (i - 1) * w2,
            means,
            yerr=stds,
            capsize=3,
            width=w2,
            label=m_labels[m],
            color=m_colors[m],
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(shots)
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("Target Macro-F1 (↑)")
    ax2.set_title("Cross-Domain Few-Shot Transfer (H5)")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=False)

    fig.suptitle(f"FreqProto-OW Track 5: SimCLR Baseline & Cross-Domain — {sub}", fontsize=11, y=1.02)
    fig.tight_layout()
    out = out_dir / "fig7_cross_domain_and_simclr.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all(
    summary_path: Path,
    out_dir: Path,
    cross_domain_path: Path | None = None,
) -> list[Path]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        fig1_ablation(data, out_dir),
        fig2_openset(data, out_dir),
        fig3_continual(data, out_dir),
        fig4_degradation_and_cost(data, out_dir),
        fig5_temp_and_gates(data, out_dir),
        fig6_fft_and_xai(data, out_dir, summary_path.parent),
    ]
    if cross_domain_path is None:
        # Auto-detect matching cross-domain JSON
        mode = data.get("mode", "cpu_smoke")
        candidate = summary_path.parent / f"cross_domain_simclr_{mode}.json"
        if candidate.exists():
            cross_domain_path = candidate
    if cross_domain_path is not None and cross_domain_path.exists():
        cd_data = json.loads(cross_domain_path.read_text(encoding="utf-8"))
        paths.append(fig7_cross_domain_and_simclr(cd_data, out_dir))
    return paths


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate 6-7 300-DPI figures for FreqProto-OW.")
    parser.add_argument("--summary", type=str, default=str(root / "results" / "exp_summary_cpu_smoke.json"))
    parser.add_argument("--cross-domain", type=str, default=None, help="Optional cross_domain_simclr_*.json for Figure 7")
    parser.add_argument("--out", type=str, default=str(root / "figures"))
    args = parser.parse_args()

    cd_p = Path(args.cross_domain) if args.cross_domain else None
    paths = generate_all(Path(args.summary), Path(args.out), cross_domain_path=cd_p)
    for p in paths:
        print(f"Saved figure -> {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
