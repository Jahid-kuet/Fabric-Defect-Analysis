"""Automated unit & integration tests for FreqProto-OW."""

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

from src.cross_domain_and_simclr import (
    SimCLRBaseline,
    discover_dataset_dir,
    nt_xent_loss,
    pretrain_simclr,
)
from src.datasets_registry import (
    apply_factory_degradation,
    create_synthetic_textile_benchmark,
    load_dataset_with_metadata,
    load_image_folder_dataset,
)
from src.etf_prototypes import AdaptiveTempETFLoss, compute_class_temperatures, generate_simplex_etf
from src.frequency_features import RadialSpectralExtractor
from src.metrics_utils import (
    compute_ece,
    compute_openset_metrics,
    compute_rmg_inspection_cost,
    compute_xai_bbox_metrics,
    holm_bonferroni,
    nadeau_bengio_ttest,
)
from src.model_freqproto import CrossGatedFusionAdapter, FreqProtoOWModel
from src.openset_continual import AnalyticContinualLearner, OpenSetDetector


@pytest.mark.parametrize("num_classes", [2, 5, 7, 12])
def test_simplex_etf_geometry(num_classes: int) -> None:
    proto = generate_simplex_etf(num_classes=num_classes, feat_dim=64, seed=42)
    assert proto.shape == (num_classes, 64)
    norms = proto.norm(dim=1)
    assert torch.allclose(norms, torch.ones(num_classes), atol=1e-5)

    gram = proto @ proto.T
    expected_off = -1.0 / (num_classes - 1)
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j:
                assert abs(float(gram[i, j].item()) - expected_off) < 1e-5
    assert proto.mean(dim=0).abs().max().item() < 1e-5


def test_adaptive_temperature_and_grad_flow() -> None:
    counts = [200, 100, 50, 20]
    temps = compute_class_temperatures(counts, tau0=0.10, alpha=0.25)
    # Strictly monotonic: rarer class -> strictly lower temperature
    for i in range(len(counts) - 1):
        assert temps[i] > temps[i + 1]

    proto = generate_simplex_etf(4, 16, seed=7)
    emb = torch.randn(8, 16, requires_grad=True)
    targets = torch.tensor([0, 0, 1, 2, 3, 1, 2, 3])
    loss_fn = AdaptiveTempETFLoss(class_counts=counts, tau0=0.10, alpha=0.25, margin=0.10)
    loss = loss_fn(emb, targets, proto)
    assert torch.isfinite(loss)
    loss.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()
    assert emb.grad.abs().sum().item() > 0.0


def test_radial_spectral_extractor_sensitivity() -> None:
    ext = RadialSpectralExtractor(num_radial_bins=16, num_angle_bins=8)
    yy, xx = torch.meshgrid(torch.arange(64).float(), torch.arange(64).float(), indexing="ij")
    periodic = (0.5 + 0.3 * torch.sin(0.9 * xx)).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
    noisy = torch.rand(1, 3, 64, 64)
    d_per, spec_per = ext(periodic, return_spectrum=True)
    d_noi, spec_noi = ext(noisy, return_spectrum=True)

    assert d_per.shape == (1, 28)
    assert spec_per.shape == (1, 64, 64)
    assert torch.isfinite(d_per).all() and torch.isfinite(d_noi).all()
    # Periodic horizontal wave must differ clearly from isotropic white noise
    assert (d_per - d_noi).abs().mean().item() > 0.05


@pytest.mark.parametrize("mode", ["dual", "spatial_only", "freq_only"])
def test_cross_gated_adapter_params_and_modes(mode: str) -> None:
    adapter = CrossGatedFusionAdapter(spatial_dim=384, freq_dim=28, embed_dim=128, mode=mode)
    assert adapter.count_trainable_params() < 1_000_000
    vs = torch.randn(4, 384)
    vf = torch.randn(4, 28)
    z, gate = adapter(vs, vf)
    assert z.shape == (4, 128)
    assert torch.allclose(z.norm(dim=1), torch.ones(4), atol=1e-5)
    assert (gate >= 0.0).all() and (gate <= 1.0).all()


def test_model_patch_heatmap_cpu() -> None:
    model = FreqProtoOWModel(num_classes=7, backbone_name="cpu_tiny", embed_dim=128, mode="dual", use_etf=True)
    imgs = torch.rand(2, 3, 64, 64)
    hms, preds = model.compute_patch_heatmap(imgs)
    assert hms.shape == (2, 64, 64)
    assert preds.shape == (2,)
    assert hms.min().item() >= -1e-6 and hms.max().item() <= 1.0 + 1e-6


def test_openset_detector_and_cost_rule() -> None:
    rng = np.random.default_rng(42)
    z_tr = np.vstack([
        rng.normal([3, 0, 0, 0], 0.35, size=(60, 4)),
        rng.normal([-3, 0, 0, 0], 0.35, size=(60, 4)),
    ])
    y_tr = np.array([0] * 60 + [1] * 60)
    z_k = np.vstack([
        rng.normal([3, 0, 0, 0], 0.35, size=(30, 4)),
        rng.normal([-3, 0, 0, 0], 0.35, size=(30, 4)),
    ])
    y_k = np.array([0] * 30 + [1] * 30)
    z_u = rng.normal([0, 4, 4, 0], 0.4, size=(40, 4))

    det = OpenSetDetector(target_known_tpr=0.95).fit(z_tr, y_tr)
    sk = det.score(z_k)["combined_ood_score"]
    su = det.score(z_u)["combined_ood_score"]
    om = compute_openset_metrics(y_k, y_k, sk, su)
    assert om["auroc"] > 0.90

    probs = np.array([[0.85, 0.15], [0.60, 0.40], [0.20, 0.80]])
    oods = np.array([0.0, 0.0, 0.0])
    f1 = det.cost_sensitive_predict(probs, oods, cost_fn=1.0, cost_fp=1.0, ood_threshold=5.0, normal_class_idx=0)
    f10 = det.cost_sensitive_predict(probs, oods, cost_fn=10.0, cost_fp=1.0, ood_threshold=5.0, normal_class_idx=0)
    assert f10.sum() >= f1.sum()


def test_analytic_continual_learner_preserves_base() -> None:
    rng = np.random.default_rng(7)
    centers = np.eye(6, 16) * 4.0
    z_b_tr = np.vstack([rng.normal(centers[c], 0.25, size=(40, 16)) for c in range(4)])
    y_b_tr = np.repeat(np.arange(4), 40)
    z_b_te = np.vstack([rng.normal(centers[c], 0.25, size=(20, 16)) for c in range(4)])
    y_b_te = np.repeat(np.arange(4), 20)

    z_n_sup = np.vstack([rng.normal(centers[c], 0.25, size=(5, 16)) for c in [4, 5]])
    y_n_sup = np.repeat([4, 5], 5)
    z_n_qry = np.vstack([rng.normal(centers[c], 0.25, size=(20, 16)) for c in [4, 5]])
    y_n_qry = np.repeat([4, 5], 20)

    acl = AnalyticContinualLearner(in_dim=16, proj_dim=256, ridge_lambda=5.0, seed=42)
    acl.fit_base(z_b_tr, y_b_tr)
    base_before = float((acl.predict(z_b_te) == y_b_te).mean())
    acl.increment_classes(z_n_sup, y_n_sup)
    base_after = float((acl.predict(z_b_te) == y_b_te).mean())
    novel_after = float((acl.predict(z_n_qry) == y_n_qry).mean())

    assert base_before >= 0.95
    assert base_after >= 0.95
    assert novel_after >= 0.90
    assert (base_before - base_after) <= 0.05


def test_metrics_and_degradations() -> None:
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    y = np.array([0, 0, 1, 1])
    assert 0.0 <= compute_ece(y, probs) <= 0.2

    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.03)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)

    nb = nadeau_bengio_ttest([0.05, 0.06, 0.04, 0.07, 0.05], n_train=80, n_test=20)
    assert nb["p_value"] < 0.05

    c = compute_rmg_inspection_cost(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]), cost_fn=5.0, cost_fp=1.0)
    assert c["cost_per_100"] == pytest.approx(150.0)

    imgs, labels, names, meta = create_synthetic_textile_benchmark(seed=1, img_size=64)
    assert imgs.shape[1:] == (3, 64, 64) and meta["is_synthetic_cpu_smoke"] is True
    for mode in ("clean", "low_light", "motion_blur", "combined"):
        out = apply_factory_degradation(imgs[:4], mode=mode)
        assert out.shape == (4, 3, 64, 64) and torch.isfinite(out).all()


def test_artifacts_notebook_and_audit() -> None:
    audit_file = ROOT / "results" / "literature_gap_audit.json"
    assert audit_file.exists()
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    assert audit["papers_audited"] == 3
    assert audit["audits"]["liu_kato_2026"]["table2_computed_avg"]["precision"] == 0.875

    nb_file = ROOT / "notebooks" / "kaggle_gpu_freqproto_full.ipynb"
    assert nb_file.exists()
    nb = json.loads(nb_file.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 8

    assert (ROOT / "paper" / "main.tex").exists()
    assert (ROOT / "paper" / "references.bib").exists()


def test_nt_xent_loss_properties() -> None:
    torch.manual_seed(0)
    z1 = torch.randn(6, 16, requires_grad=True)
    # Identical pairs should achieve strictly lower NT-Xent loss than random negatives
    loss_same = nt_xent_loss(z1, z1.detach().clone(), temperature=0.1)
    z_rand = torch.randn(6, 16)
    loss_rand = nt_xent_loss(z1, z_rand, temperature=0.1)
    assert torch.isfinite(loss_same) and torch.isfinite(loss_rand)
    assert loss_same.item() < loss_rand.item()
    loss_same.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()


def test_simclr_baseline_cpu_pretrain() -> None:
    imgs = torch.rand(12, 3, 64, 64)
    model = SimCLRBaseline(encoder_name="cpu_tiny", proj_dim=32, seed=42)
    info = pretrain_simclr(model, imgs, temperature=0.1, epochs=2, batch_size=6, device="cpu", seed=42)
    assert len(info["loss_history"]) == 2
    assert np.isfinite(info["final_loss"])
    h, z = model(imgs[:2])
    assert h.shape == (2, 128) and z.shape == (2, 32)


def test_discover_dataset_dir_kaggle_mock(tmp_path: Path) -> None:
    mock_kaggle = tmp_path / "input"
    tilda_dir = mock_kaggle / "angelolmg-tilda-400" / "tilda-400"
    aitex_dir = mock_kaggle / "nexuswho-aitex-fabric"
    tilda_dir.mkdir(parents=True)
    aitex_dir.mkdir(parents=True)
    found_tilda = discover_dataset_dir("tilda", search_roots=[tmp_path / "raw", mock_kaggle])
    found_aitex = discover_dataset_dir("aitex", search_roots=[tmp_path / "raw", mock_kaggle])
    found_missing = discover_dataset_dir("chenab", search_roots=[tmp_path / "raw", mock_kaggle])
    assert found_tilda is not None and "tilda" in found_tilda.name.lower()
    assert found_aitex == aitex_dir
    assert found_missing is None


def test_cross_domain_smoke_outputs_and_fig7() -> None:
    cd_json = ROOT / "results" / "cross_domain_simclr_cpu_smoke.json"
    assert cd_json.exists()
    cd = json.loads(cd_json.read_text(encoding="utf-8"))
    assert cd["is_synthetic_cpu_smoke"] is True
    assert "SimCLR_cpu_tiny_T0.1" in cd["simclr_temperature_audit"]
    assert "SimCLR_cpu_tiny_T0.8" in cd["simclr_temperature_audit"]
    assert "FreqProto_OW_Full" in cd["simclr_temperature_audit"]
    assert "5-shot" in cd["cross_domain_few_shot"]
    assert "10-shot" in cd["cross_domain_few_shot"]
    assert "20-shot" in cd["cross_domain_few_shot"]
    assert "h5_nadeau_bengio_tests" in cd

    fig7 = ROOT / "figures" / "fig7_cross_domain_and_simclr.png"
    assert fig7.exists() and fig7.stat().st_size > 10_000


def test_yolov8_loader_and_wrapper(tmp_path: Path) -> None:
    ds_root = tmp_path / "wrapper" / "fabricDD.v2i.yolov8"
    img_dir = ds_root / "train" / "images"
    lbl_dir = ds_root / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    (ds_root / "data.yaml").write_text(
        "nc: 3\nnames: ['alpha', 'beta', 'gamma']\n", encoding="utf-8"
    )
    # Create 3 dummy image files
    for name in ("a.jpg", "b.jpg", "empty.jpg"):
        (img_dir / name).write_bytes(b"fake")
    # a.jpg -> single class 0
    (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    # b.jpg -> multi-box: tiny class 0 box vs large class 2 box -> primary must be 2
    (lbl_dir / "b.txt").write_text(
        "0 0.2 0.2 0.05 0.05\n2 0.5 0.5 0.4 0.5\n", encoding="utf-8"
    )
    # empty.jpg -> empty label -> must be skipped
    (lbl_dir / "empty.txt").write_text("", encoding="utf-8")

    paths, labels, names, bboxes, meta = load_dataset_with_metadata(tmp_path / "wrapper")
    assert names == ["alpha", "beta", "gamma"]
    assert len(paths) == 2
    assert labels == [0, 2]
    assert meta["num_empty_skipped"] == 1
    assert meta["num_multiclass_images"] == 1
    assert bboxes is not None and len(bboxes[1]) == 2

    # Backward-compatible wrapper auto-detects YOLOv8
    p2, l2, n2 = load_image_folder_dataset(tmp_path / "wrapper")
    assert p2 == paths and l2 == labels and n2 == names


def test_xai_bbox_metrics() -> None:
    hm = np.zeros((1, 20, 20), dtype=np.float64)
    hm[0, 5:15, 5:15] = 1.0  # exact match to centered 0.5x0.5 box
    boxes = [[(0, 0.5, 0.5, 0.5, 0.5)]]
    m = compute_xai_bbox_metrics(hm, boxes, threshold=0.5)
    assert m["point_acc"] == pytest.approx(1.0)
    assert m["iou_heat"] == pytest.approx(1.0)
    assert m["relevance_score"] == pytest.approx(1.0)
    assert m["n_eval"] == 1


def test_discover_kaggle_3level_datasets(tmp_path: Path) -> None:
    base = tmp_path / "kaggle" / "input" / "datasets"
    c_dir = base / "afiahr" / "chenab-7defects"
    a_dir = base / "nexuswho" / "aitex-fabric-image-database"
    t_dir = base / "angelolmg" / "tilda-400"
    (c_dir / "train" / "images").mkdir(parents=True)
    (c_dir / "data.yaml").write_text("nc: 7\nnames: ['a']\n", encoding="utf-8")
    (a_dir / "Defect_images").mkdir(parents=True)
    (a_dir / "NODefect_images").mkdir(parents=True)
    (a_dir / "Mask_images").mkdir(parents=True)
    (t_dir / "images").mkdir(parents=True)
    (t_dir / "labels").mkdir(parents=True)
    (t_dir / "masks").mkdir(parents=True)

    roots = [tmp_path / "empty_raw", tmp_path / "kaggle" / "input"]
    assert discover_dataset_dir("chenab", search_roots=roots) == c_dir
    assert discover_dataset_dir("aitex", search_roots=roots) == a_dir
    assert discover_dataset_dir("tilda", search_roots=roots) == t_dir


def test_aitex_and_flat_yolo_tilda_loaders(tmp_path: Path) -> None:
    # Mock AITEX (must ignore Mask_images)
    aitex = tmp_path / "aitex"
    for d in ("Defect_images", "NODefect_images", "Mask_images"):
        (aitex / d).mkdir(parents=True)
    for i in range(10):
        (aitex / "NODefect_images" / f"00{i}_000_00.png").write_bytes(b"ok")
    for i in range(10):
        (aitex / "Defect_images" / f"00{i}_002_00.png").write_bytes(b"def")
    for i in range(5):
        (aitex / "Mask_images" / f"00{i}_002_00_mask.png").write_bytes(b"mask")

    p_a, y_a, n_a, b_a, m_a = load_dataset_with_metadata(aitex)
    assert m_a["format"] == "aitex"
    assert n_a == ["normal", "defect_002"]
    assert len(p_a) == 20 and b_a is None
    assert all("Mask_images" not in p for p in p_a)

    # Mock flat YOLO TILDA-400 (must ignore masks, preserve bboxes & normal images)
    tilda = tmp_path / "tilda"
    for d in ("images", "labels", "masks"):
        (tilda / d).mkdir(parents=True)
    for i in range(6):
        (tilda / "images" / f"n{i}.png").write_bytes(b"ok")
        (tilda / "labels" / f"n{i}.txt").write_text("", encoding="utf-8")
        (tilda / "masks" / f"n{i}.png").write_bytes(b"mask")
    for i in range(6):
        (tilda / "images" / f"d{i}.png").write_bytes(b"def")
        (tilda / "labels" / f"d{i}.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    p_t, y_t, n_t, b_t, m_t = load_dataset_with_metadata(tilda)
    assert m_t["format"] == "yolov8_flat"
    assert n_t == ["normal", "defect_1"]
    assert len(p_t) == 12 and b_t is not None
    assert sum(1 for y in y_t if y == 0) == 6
    assert sum(1 for y in y_t if y == 1) == 6
    assert all("masks" not in p for p in p_t)


def test_real_gpu_results_and_latex_populated() -> None:
    real_jsons = [
        "exp_summary_chenab_dinov2_vits14.json",
        "exp_summary_chenab_resnet50.json",
        "exp_summary_aitex_dinov2_vits14.json",
        "exp_summary_tilda_dinov2_vits14.json",
        "cross_domain_simclr_chenab_to_aitex.json",
        "cross_domain_simclr_chenab_to_tilda.json",
    ]
    for name in real_jsons:
        p = ROOT / "results" / name
        assert p.exists(), f"Missing real GPU JSON: {p}"
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d.get("is_synthetic_cpu_smoke") is False

    for i in range(1, 8):
        matches = list((ROOT / "figures").glob(f"fig{i}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 50_000

    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    assert r"\todo{--}" not in tex
    assert r"\todo{XX" not in tex
    assert r"\todo{X." not in tex
    assert (ROOT / "docs" / "MILESTONE_2_REAL_GPU_RESULTS.md").exists()
