# FreqProto-OW: Frequency-Guided Hyperspherical Prototype Adaptation for Open-Set and Few-Shot Continual Fabric Defect Recognition

A clean, modular, publication-grade research repository bridging verified methodological gaps in 2024–2026 fabric defect detection literature:
- **Islam et al. (2026)**, *IEEE Access* 14:57256–57281 (`10.1109/access.2026.3678495`)
- **Liu & Kato (2026)**, *JFST* 82(7):153–160 (`10.2115/fiberst.2026-0023`)
- **Yan (2024)**, *J. Ind. Intell.* 2(4):218–229 (`10.56578/jii020403`)

## Current Status: CPU-Complete & GPU-Ready
- **Completed & Verified on CPU:**
  - Formal literature gap & arithmetic discrepancy audit (`src/audit_literature_gaps.py` → `results/literature_gap_audit.json`)
  - Complete mathematical specification & algorithms (`docs/METHODOLOGY_MATH_SPEC.md`, `docs/MILESTONE_1_GAP_AUDIT_AND_SAP.md`)
  - Full PyTorch/NumPy/SciPy methodological implementation (`src/`)
  - Public dataset registry & leak-free deterministic split generator (`src/datasets_registry.py`, `src/download_datasets.py`)
  - End-to-end CPU smoke benchmark on procedural imbalanced 7-class synthetic textiles (`results/exp_summary_cpu_smoke.json`)
  - 7 publication-quality 300-DPI figures (`figures/fig1`–`fig7`) stamped as synthetic CPU verification
  - Faithful AMP-FP16 `SimCLR` baseline (`T=0.1` vs `T=0.8`) & Cross-Domain Few-Shot Transfer module (`src/cross_domain_and_simclr.py`, Hypothesis H5)
  - Auto-discovery of mounted Kaggle `/kaggle/input/*` datasets
  - Automated unit & integration test suite (`tests/test_freqproto_pipeline.py`)
  - Self-contained one-run Kaggle/Colab GPU notebook (`notebooks/kaggle_gpu_freqproto_full.ipynb`) + playbook (`docs/GPU_EXECUTION_PLAYBOOK.md`)
  - IEEEtran conference/journal LaTeX manuscript skeleton (`paper/main.tex`, `paper/references.bib`)
- **Deferred to GPU Phase (~25–35 min on free Kaggle `T4 x2`):**
  - Attaching public datasets (`Chenab`, `AITEX`, `TILDA-400`, `MVTec AD Textile`)
  - Running `src/run_experiments.py --mode gpu_full` + `src/cross_domain_and_simclr.py --mode gpu_full`
  - Replacing `\todo{...}` placeholders in `paper/main.tex` with real GPU results and regenerating figures (banner auto-removed)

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
