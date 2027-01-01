"""Programmatic literature gap & arithmetic audit for the 3 Fabric_Defect papers.

Verifies exact numeric discrepancies cited in docs/MILESTONE_1_GAP_AUDIT_AND_SAP.md
and exports a machine-readable audit manifest to results/literature_gap_audit.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict


def run_audit() -> Dict[str, Any]:
    # 1. Liu & Kato (2026), JFST 82(7):153-160 — Table 2 per-category metrics
    liu_table2 = {
        "Color Mismatch": {"precision": 0.95, "recall": 0.92, "f1": 0.93},
        "Pattern Error": {"precision": 0.88, "recall": 0.94, "f1": 0.91},
        "Pitch Difference": {"precision": 0.85, "recall": 0.89, "f1": 0.87},
        "Weave Error": {"precision": 0.82, "recall": 0.84, "f1": 0.83},
    }
    prec_mean = sum(v["precision"] for v in liu_table2.values()) / len(liu_table2)
    rec_mean = sum(v["recall"] for v in liu_table2.values()) / len(liu_table2)
    f1_mean = sum(v["f1"] for v in liu_table2.values()) / len(liu_table2)

    liu_audit = {
        "citation": "Liu & Kato (2026), JFST 82(7):153-160, doi:10.2115/fiberst.2026-0023",
        "dataset_size": 120,
        "dataset_public": False,
        "requires_proprietary_cad": "Shima Seiki APEX Fiz",
        "hardware": "NVIDIA RTX 4090 (FPS/latency not reported)",
        "table2_reported_avg": {"precision": 0.86, "recall": 0.90, "f1": 0.89},
        "table2_computed_avg": {
            "precision": round(prec_mean, 4),
            "recall": round(rec_mean, 4),
            "f1": round(f1_mean, 4),
        },
        "precision_discrepancy": round(prec_mean - 0.86, 4),
        "weakest_category": "Weave Error",
        "weakest_f1": 0.83,
        "missing_capabilities": [
            "defect_classification",
            "open_set_rejection",
            "explainable_ai",
            "moving_loom_blur_and_low_light_eval",
            "cost_sensitive_thresholding",
            "runtime_fps_benchmark",
        ],
    }

    # 2. Islam et al. (2026), IEEE Access 14:57256-57281 — internal discrepancies
    islam_audit = {
        "citation": "Islam et al. (2026), IEEE Access 14:57256-57281, doi:10.1109/access.2026.3678495",
        "dataset": "Chenab Textile + Roboflow (~2800 images, 7 classes, single factory)",
        "severe_imbalance": {
            "stain_share_pct": ">50%",
            "gray_stitch_approx": 300,
            "selvet_approx": 290,
        },
        "discrepancies": {
            "abstract_best_temp_T01_acc": {"fine_tuned": 91.4, "top1": 91.97},
            "table9_simclr_r50_epoch50_T08_acc": 93.5,
            "table11_macro_f1": 0.86,
            "prose_claimed_macro_f1": 0.98,
            "table13_ablation_f1": 0.9851,
            "table13_reports_map50_on_classification_task": True,
        },
        "missing_capabilities": [
            "cross_domain_validation",
            "open_set_recognition",
            "continual_learning",
            "adaptive_class_temperature",
            "frequency_domain_features",
            "cost_sensitive_thresholding",
            "edge_fps_benchmark",
        ],
    }

    # 3. Yan (2024), J. Ind. Intell. 2(4):218-229 — formula & speed audit
    # Verify Eq. (24) formula anomaly at n_TP = 50, n_FP = 50 and n_FP = 60
    eq24_at_equal = "division_by_zero"
    eq24_when_fp_gt_tp = 60 / (50 - 60)  # negative (-6.0), invalid rate
    eq21_psnr_error_factor = 101.0 / 10.0  # 10.1x typo in PSNR prefactor

    # Verify Eq. (6) HSI intensity typo at R=1, G=1, B=1 -> (3*1+1+1)/3 = 1.6667 > 1.0
    eq6_white_pixel_output = (3 * 1.0 + 1.0 + 1.0) / 3.0
    correct_intensity_white_pixel = (1.0 + 1.0 + 1.0) / 3.0

    # Latency FPS
    reported_latency_sec = 1.1
    effective_fps = 1.0 / reported_latency_sec

    yan_audit = {
        "citation": "Yan (2024), J. Ind. Intell. 2(4):218-229, doi:10.56578/jii020403",
        "reported_latency_sec_per_slice": reported_latency_sec,
        "effective_fps": round(effective_fps, 3),
        "target_conveyor_fps_min": 30.0,
        "speed_deficit_factor": round(30.0 / effective_fps, 1),
        "tabulated_images_for_psnr_ssim_vif": 5,
        "psnr_range_db": [7.53, 12.54],
        "formula_typos": {
            "eq6_intensity_labelled_S_at_white_pixel": round(eq6_white_pixel_output, 4),
            "eq6_correct_intensity_at_white_pixel": round(correct_intensity_white_pixel, 4),
            "eq21_psnr_factor_typo_ratio": eq21_psnr_error_factor,
            "eq24_fdr_at_nTP50_nFP50": eq24_at_equal,
            "eq24_fdr_at_nTP50_nFP60": round(eq24_when_fp_gt_tp, 2),
        },
        "missing_capabilities": [
            "deep_feature_representation",
            "printed_or_complex_fabric_eval",
            "public_benchmark_dataset",
            "defect_classification",
            "robust_quantile_threshold",
        ],
    }

    # Check finite-sample sanity
    assert math.isclose(liu_audit["table2_computed_avg"]["precision"], 0.875, abs_tol=1e-4)
    assert liu_audit["precision_discrepancy"] == 0.015
    assert yan_audit["formula_typos"]["eq6_intensity_labelled_S_at_white_pixel"] > 1.0
    assert yan_audit["formula_typos"]["eq24_fdr_at_nTP50_nFP60"] < 0.0

    return {
        "audit_version": "1.0",
        "project": "FreqProto-OW",
        "papers_audited": 3,
        "audits": {
            "liu_kato_2026": liu_audit,
            "islam_etal_2026": islam_audit,
            "yan_2024": yan_audit,
        },
        "freqproto_ow_hypotheses": [
            "H1: Adaptive-tau_c + Simplex ETF > Fixed-T contrastive on Macro-F1 & Minority-F1",
            "H2: Dual-Domain (Spatial+2D-FFT) > Spatial-Only on weave/periodic & blurred fabrics",
            "H3: Mahalanobis+Energy+Weibull EVT > MSP/Energy on Open-Set AUROC & OSCR",
            "H4: Replay-Free Analytic FSCIL > Naive Fine-Tuning on Forgetting Rate & Harmonic Mean",
            "H5: Cross-domain generalization Chenab -> AITEX / TILDA-400 (GPU phase)",
        ],
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "results" / "literature_gap_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = run_audit()
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved literature gap audit -> {out_path}")
    print(
        f"  Liu & Kato (2026) Table 2 Precision mean: computed="
        f"{report['audits']['liu_kato_2026']['table2_computed_avg']['precision']} "
        f"vs reported={report['audits']['liu_kato_2026']['table2_reported_avg']['precision']}"
    )
    print(
        f"  Yan (2024) effective FPS: {report['audits']['yan_2024']['effective_fps']} "
        f"(deficit: {report['audits']['yan_2024']['speed_deficit_factor']}x below 30 FPS)"
    )


if __name__ == "__main__":
    main()
