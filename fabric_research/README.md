# FreqProto-OW: Frequency-Guided Hyperspherical Prototype Adaptation for Open-Set and Few-Shot Continual Fabric Defect Recognition

A clean, modular, publication-grade research repository bridging verified methodological gaps in 2024–2026 fabric defect detection literature:
- **Islam et al. (2026)**, *IEEE Access* 14:57256–57281 (`10.1109/access.2026.3678495`)
- **Liu & Kato (2026)**, *JFST* 82(7):153–160 (`10.2115/fiberst.2026-0023`)
- **Yan (2024)**, *J. Ind. Intell.* 2(4):218–229 (`10.56578/jii020403`)

## Current Status: Complete — Real Kaggle GPU Benchmarks Verified (`Chenab`, `AITEX`, `TILDA-400`)
- **Verified Real-GPU Results (Kaggle Free `T4 x2` — all 6 JSONs `is_synthetic_cpu_smoke: false`):**
  - Full empirical report: [`docs/MILESTONE_2_REAL_GPU_RESULTS.md`](docs/MILESTONE_2_REAL_GPU_RESULTS.md)
  - Camera-ready 300-DPI figures (`figures/fig1`–`fig7`, no synthetic banner)
  - Populated IEEEtran manuscript: [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib)
- **Completed Infrastructure & Verification:**
  - Formal literature gap & arithmetic discrepancy audit (`src/audit_literature_gaps.py` → `results/literature_gap_audit.json`)
  - Complete mathematical specification & algorithms (`docs/METHODOLOGY_MATH_SPEC.md`, `docs/MILESTONE_1_GAP_AUDIT_AND_SAP.md`)
  - Native loaders for split YOLOv8 (`Chenab`), `AITEX`, and flat-YOLO (`TILDA-400`) with 3-level Kaggle auto-discovery
  - Automated unit & real-GPU integrity test suite (`tests/test_freqproto_pipeline.py`)

## Headline Real Kaggle GPU Results (Zero Cherry-Picking)

| Benchmark / Track | Key Result |
|---|---|
| **vs. Islam et al. (2026) `SimCLR-ResNet50` (`Chenab`)** | `T=0.1` (`94.41%` FTAcc, `Macro-F1 0.9412`) > `T=0.8` (`91.77%`, `0.9167`); **`FreqProto-OW` (`DINOv2-S`, 164K params): `96.58%–97.52%` (`Macro-F1 0.9588–0.9687`, `ECE 0.0196–0.0265`)** |
| **Track 1 Closed-Set (`DINOv2-S`)** | `Chenab` (5s): **`97.30%–97.67%`** (`Min-F1 0.9631`, `ARI 0.947`); `AITEX`: **`+4.67 pp`** Macro-F1 vs CE (`0.5160` vs `0.4693`); `TILDA-400`: **`+1.97 pp`** vs Spatial-Only (`0.8955`) |
| **Track 2 Open-Set** | `AITEX`: **`FreqProto_OW_EVT` `AUROC 0.8193 / OSCR 0.6967`** (`+12.1 pp` vs MSP); `Chenab`: `Energy 0.9114` vs `FreqProto_OW_EVT 0.9050` |
| **Track 3 Replay-Free 5-Shot FSCIL** | **`0.00%` forgetting** on `Chenab` (`53.8 ms`), `1.48%` `TILDA`, `2.65%` `AITEX` (vs `30.4–46.0%` naive fine-tune), diagnosing the **Neural Collapse Stability–Plasticity Paradox** (low novel acc `1.8–11.9%`) |
| **Track 4 RMG Cost (`10:1` FN:FP)** | Cost per 100 patches cut by **`−38.1%`** (`Chenab`: `11.80→7.30`), **`−62.9%`** (`AITEX`: `100.00→37.10`), **`−46.3%`** (`TILDA`: `41.00→22.00`) |
| **Track 5 Cross-Domain H5 (`Chenab→TILDA`, 20-shot)** | Raw frozen `DINOv2-S+2D-FFT` (`0.7573`) > `SimCLR-ResNet50` (`0.5620`) > collapsed adapter (`0.3712`) |
| **Track 5 Zero-Box BBox XAI (`Chenab`, `n=256`)** | `PointAcc = 40.6%`, `IoU-Heat = 0.214`, `Relevance = 0.245` |

## Repository Layout
```text
fabric_research/
├── docs/
│   ├── MILESTONE_1_GAP_AUDIT_AND_SAP.md   # Audit of 3 papers + pre-specified SAP (H1–H5)
│   ├── METHODOLOGY_MATH_SPEC.md           # Full LaTeX math spec & Algorithms 1–2
│   └── GPU_EXECUTION_PLAYBOOK.md          # Step-by-step Kaggle/Colab T4 run guide
├── src/
│   ├── frequency_features.py              # Parameter-free 2D-FFT radial-azimuthal extractor
│   ├── etf_prototypes.py                  # Simplex ETF prototypes + AdaptiveTempETFLoss
│   ├── model_freqproto.py                 # BackboneWrapper + CrossGatedFusionAdapter + Patch XAI
│   ├── openset_continual.py               # OpenSetDetector (LW-Mahalanobis+Energy+EVT) + Analytic FSCIL
│   ├── cross_domain_and_simclr.py         # Faithful SimCLR (T=0.1/0.8), H5 transfer & Kaggle auto-discovery
│   ├── metrics_utils.py                   # ECE, OSCR, H-score, forgetting, RMG cost, bootstrap/Holm/NB
│   ├── datasets_registry.py               # Public dataset catalog, splits, degradations, synthetic bench
│   ├── download_datasets.py               # CLI downloader & split manifest generator
│   ├── audit_literature_gaps.py           # Programmatic arithmetic & formula audit
│   ├── run_experiments.py                 # Master 5-track experiment runner (cpu_smoke / gpu_full)
│   └── make_figures.py                    # 7 camera-ready 300-DPI PNG figures
├── notebooks/
│   └── kaggle_gpu_freqproto_full.ipynb    # One-run Kaggle T4x2 / Colab GPU notebook
├── paper/
│   ├── main.tex                           # IEEEtran two-column LaTeX skeleton (Tables I–IV)
│   └── references.bib                     # Verified BibTeX references
├── results/                               # Audit JSON, smoke JSON/CSV, cross-domain JSON/CSV, XAI npz
├── figures/                               # 7 generated 300-DPI PNGs
├── tests/
│   └── test_freqproto_pipeline.py         # Full automated test suite
├── requirements.txt
└── README.md
```

## Quick CPU Verification Commands
```powershell
.\.venv\Scripts\python.exe src\audit_literature_gaps.py
.\.venv\Scripts\python.exe src\run_experiments.py --mode cpu_smoke --epochs 12 --seeds 42 43
.\.venv\Scripts\python.exe src\cross_domain_and_simclr.py --mode cpu_smoke --epochs 10 --simclr-epochs 8 --seeds 42 43
.\.venv\Scripts\python.exe src\make_figures.py --summary results\exp_summary_cpu_smoke.json --cross-domain results\cross_domain_simclr_cpu_smoke.json
.\.venv\Scripts\pytest.exe tests\ -v
```

## Repository Origin
Synced on branch `main` at [Jahid-kuet/Fabric-Defect-Analysis](https://github.com/Jahid-kuet/Fabric-Defect-Analysis).
