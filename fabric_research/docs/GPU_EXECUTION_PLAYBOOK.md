# GPU Execution Playbook (Kaggle Free T4×2 / Google Colab T4)

Everything in this repository is already implemented and CPU-verified. When you get access to a GPU (e.g., Kaggle Free Tier `T4×2` — 30 hrs/week free), follow these 5 steps to generate the final real-dataset paper numbers and 300-DPI figures.

## Estimated Runtime on Single T4 GPU
| Step | Command / Action | Est. Time |
|---|---|---|
| 1. Setup & deps | `pip install timm albumentations kaggle gdown` | ~1 min |
| 2. Auto-discover public data | Attach `AITEX`, `TILDA-400`, `Chenab` via Kaggle **Add Input** (`discover_dataset_dir`) | ~1–3 min |
| 3. Tracks 1–4 + XAI (5 seeds) | `src/run_experiments.py --mode gpu_full --backbone dinov2_vits14 --epochs 40` | ~8–12 min |
| 4. Controlled `SimCLR-ResNet50` ($T=0.1$ vs $0.8$) + Cross-Domain H5 | `src/cross_domain_and_simclr.py --mode gpu_full --simclr-epochs 50 --splits 10` | ~12–18 min |
| 5. All 7 300-DPI Figures | `src/make_figures.py --summary results/exp_summary_gpu_full.json --cross-domain results/cross_domain_simclr_gpu_full.json` | ~1 min |

**Total GPU time needed:** **~25–35 minutes** (only ~2% of Kaggle's 30 hr/week free quota)!

## Quick Command Sequence
```bash
# 0. Clone the repository (or pull latest if already cloned)
git clone https://github.com/Jahid-kuet/Fabric-Defect-Analysis.git
cd Fabric-Defect-Analysis/fabric_research

# 1. Verify dataset structure (auto-discovers both data/raw/ and /kaggle/input/*)
python src/download_datasets.py --dataset all --verify

# 2. Run full 5-seed GPU benchmark on Chenab Textile (primary IEEE Access 2026 comparison)
python src/run_experiments.py \
  --mode gpu_full \
  --dataset chenab \
  --backbone dinov2_vits14 \
  --epochs 40 \
  --seeds 42 43 44 45 46 \
  --device cuda

# 3. Run baseline backbone comparison & external datasets
python src/run_experiments.py --mode gpu_full --dataset chenab --backbone resnet50 --epochs 40 --seeds 42 43 44 45 46 --device cuda
python src/run_experiments.py --mode gpu_full --dataset aitex --backbone dinov2_vits14 --epochs 40 --seeds 42 43 44 45 46 --device cuda
python src/run_experiments.py --mode gpu_full --dataset tilda --backbone dinov2_vits14 --epochs 40 --seeds 42 43 44 45 46 --device cuda

# 4. Run faithful SimCLR-ResNet50 (T=0.1 vs T=0.8) audit + Cross-Domain H5 (Chenab -> AITEX / TILDA)
python src/cross_domain_and_simclr.py \
  --mode gpu_full --source chenab --target aitex \
  --backbone dinov2_vits14 --simclr-encoder resnet50 \
  --simclr-epochs 50 --epochs 40 --splits 10 \
  --seeds 42 43 44 45 46 --device cuda --out-tag chenab_to_aitex

python src/cross_domain_and_simclr.py \
  --mode gpu_full --source chenab --target tilda \
  --backbone dinov2_vits14 --simclr-encoder resnet50 \
  --simclr-epochs 50 --epochs 40 --splits 10 \
  --seeds 42 43 44 45 46 --device cuda --out-tag chenab_to_tilda

# 5. Regenerate all 7 camera-ready 300-DPI figures (automatically removes CPU Smoke banner)
python src/make_figures.py \
  --summary results/exp_summary_gpu_full.json \
  --cross-domain results/cross_domain_simclr_chenab_to_aitex.json \
  --out figures/
```

## Updating the Paper Manuscript
1. Copy the verified numeric tables from `results/exp_summary_gpu_full.json` and `results/tables_gpu_full.csv` into the `\todo{...}` cells inside `paper/main.tex`.
2. Re-compile `paper/main.tex` with `pdflatex -> bibtex -> pdflatex -> pdflatex` (or upload the `paper/` + `figures/` folders to Overleaf).
3. Double-check that every reported p-value respects the exact `(k+1)/(B+1)` bootstrap floor and Holm–Bonferroni correction.
