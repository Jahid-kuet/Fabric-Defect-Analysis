# Milestone 1: Literature Gap Audit & Pre-Specified Statistical Analysis Plan (SAP)

**Project:** *FreqProto-OW: Frequency-Guided Hyperspherical Prototype Adaptation for Open-Set and Few-Shot Continual Fabric Defect Recognition*  
**Status:** Complete (CPU-verified; GPU real-dataset execution deferred)

---

## 1. Audited Baseline Papers (Local Collection)

All findings below are audited directly against the three peer-reviewed open-access papers stored in `Fabric_Defect/`.

### Paper A — Islam et al. (2026), *IEEE Access*
- **Citation:** R. U. Islam, I. Jahan, M. S. Islam, T. A. Pantho, M. A. Ahammed, M. R. A. Rashid, A. W. Reza, and S. H. Ripon, "Temperature-Optimized Self-Supervised Contrastive Learning Enables Data-Efficient and Explainable Fabric Defect Detection," *IEEE Access*, vol. 14, pp. 57256–57281, 2026. DOI: `10.1109/access.2026.3678495`.
- **Method:** SimCLR / BYOL / SwAV with ResNet-18, ResNet-50, and ViT backbones at fixed temperatures $T \in \{0.1, 0.5, 0.8\}$ on ~2,800 Chenab Textile + Roboflow images (7 classes: `baekra`, `color_issues`, `contamination`, `cut`, `gray_stitch`, `selvet`, `stain`), plus LayerCAM XAI.
- **Verified Methodological Limitations:**
  1. **Single-factory domain bias:** All experiments derive from Chenab Textile (supplemented with Roboflow unflattened crops). No cross-domain evaluation on `AITEX`, `TILDA`, or `MVTec AD`.
  2. **Closed-set assumption (no open-set / continual learning):** Restricted to 7 fixed classes; unseen defect morphologies are forced into known labels, and adding a new defect requires full retraining.
  3. **Severe class imbalance under fixed temperature ($T=0.1$):** `stain` accounts for $>50\%$ of images, while `gray_stitch` (~300) and `selvet` (~290) are severely underrepresented. Fixed temperature causes majority gradients to dominate the hypersphere, leaving `color_issues` and `baekra` overlapping in t-SNE.
  4. **Pure ViT collapse in low-data regimes:** ViT lacks inductive locality priors and trails ResNet-50 under small-data contrastive training.
  5. **CAM-only localization:** Post-hoc CAM maps blur small/multi-defect regions and are not derived from calibrated anomaly similarity.
  6. **Unweighted decision rule:** Standard `argmax` ignores asymmetric garment-industry cost where a missed defect ($C_{\text{FN}}$) is far costlier than a false alarm ($C_{\text{FP}}$).
- **Internal Numeric & Reporting Discrepancies Flagged:**
  1. **Temperature discrepancy:** Abstract reports best accuracy at $T=0.1$ (91.4% fine-tuned / 91.97% top-1), whereas Table 9 shows SimCLR-ResNet50 reaching **93.5%** at $T=0.8$, Epoch 50.
  2. **Macro-F1 discrepancy:** Table 11 reports classwise **Macro-F1 = 0.86**, whereas prose claims "98% macro F1" and Table 13 reports F1 = **0.9851**.
  3. **Task-metric mismatch:** Table 13 reports `mAP@50` (an object-detection metric requiring bounding boxes) for an image-classification pipeline.

### Paper B — Liu & Kato (2026), *JFST*
- **Citation:** M. Liu and S. Kato, "FabricDefectNet: An AI-Driven Fabric Inspection System Utilizing Simulation Images as Reference Information," *Journal of Fiber Science and Technology (JFST)*, vol. 82, no. 7, pp. 153–160, 2026. DOI: `10.2115/fiberst.2026-0023`.
- **Method:** Uses *APEX Fiz* CAD simulation images as reference templates, aligns scanned fabric patches via `LightGlue` + `Thin Plate Spline (TPS)` warping, and computes real-vs-real intermediate CNN cosine distance (threshold `0.8`). Average F1 = 0.89 on 120 samples (6 fabrics × 20).
- **Verified Methodological Limitations:**
  1. **Proprietary CAD dependency:** Requires *Shima Seiki APEX Fiz* design files per SKU — unavailable in most RMG and multi-vendor factories.
  2. **Heavy hardware & unmeasured latency:** Requires an `NVIDIA RTX 4090`, yet reports **no ms/image or FPS** numbers despite claiming real-time support.
  3. **Static 1200 ppi flatbed scan assumption:** No validation under moving-loom motion blur, vibration, low illumination, or lustrous yarn glare.
  4. **2D warping & fixed threshold (`0.8`):** Fails on 3D textures/shadows; weakest performance occurs on **`Weave Error` (F1 = 0.83)** where periodic frequency structure breaks.
  5. **No defect classification or XAI:** Outputs only a binary heatmap; assumes repeating patterns and a defect-free reference patch $C_1$.
  6. **Tiny private dataset (120 samples):** Cannot be reproduced independently.
- **Arithmetic Discrepancy Flagged:**
  - In Table 2, per-category Precisions are `0.95` (Color Mismatch), `0.88` (Pattern Error), `0.85` (Pitch Difference), `0.82` (Weave Error). Their arithmetic mean is **0.875**, yet the table reports **0.86**. (Recall mean: `(0.92+0.94+0.89+0.84)/4 = 0.8975 ≈ 0.90`; F1 mean: `(0.93+0.91+0.87+0.83)/4 = 0.885 ≈ 0.89`.)

### Paper C — Yan (2024), *J. Ind. Intell.*
- **Citation:** L. Yan, "Enhanced Low-Illumination Image Defect Detection Using Machine Vision," *Journal of Industrial Intelligence*, vol. 2, no. 4, pp. 218–229, 2024. DOI: `10.56578/jii020403`.
- **Method:** Noise-estimation base/detail decomposition + `RGB -> HSI` adaptive Otsu thresholding + `16×16` Energy Local Binary Pattern (`ELBP`) log-likelihood ratio (`T = Max(Tr)`).
- **Verified Methodological Limitations:**
  1. **Non-real-time latency:** `1.1 s/slice` (~0.91 FPS), far below industrial conveyor requirements (≥30 FPS).
  2. **Handcrafted `16×16` ELBP:** Brittle on complex printed fabrics, multi-scale defects, and irregular textures.
  3. **Fragile outlier threshold (`T = Max(Tr)`):** A single lint particle or crease inflates `Max(Tr)` and suppresses real defects.
  4. **Minimal & undisclosed dataset:** Tabulates PSNR/SSIM/VIF on only 5 images (`PSNR = 7.53–12.54 dB`); total sample count, splits, and fabric types are undisclosed.
- **Mathematical Formula Typos Flagged:**
  - **Eq. (6):** Labels Intensity $I$ incorrectly as $S = \frac{3R+G+B}{3}$ (correct: $I = \frac{R+G+B}{3}$).
  - **Eq. (21):** PSNR written with factor `101 log10` instead of `10 log10`.
  - **Eq. (24):** False detection rate written as $f = \frac{n_{\text{FP}}}{n_{\text{TP}} - n_{\text{FP}}}$ (undefined when $n_{\text{TP}} = n_{\text{FP}}$, negative when $n_{\text{FP}} > n_{\text{TP}}$).

---

## 2. How FreqProto-OW Directly Bridges These Gaps

| Gap Identified in 2024–2026 Literature | Paper(s) Affected | FreqProto-OW Solution |
|---|---|---|
| Fixed temperature $T$ under severe class imbalance | Islam et al. (2026) | Class-frequency-adaptive $\tau_c = \text{clip}(\tau_0(n_c/N_{\max})^\alpha)$ + fixed Simplex ETF prototypes |
| Spatial-only ViT struggles on periodic/weave defects | Islam (2026), Liu & Kato (2026) | Dual-domain frozen `DINOv2-ViT-S/14` + 2D-FFT radial-azimuthal spectral branch with cross-gated fusion (`<1M` trainable params) |
| Closed-set only (unknown defects misclassified) | Islam (2026), Liu & Kato (2026) | Regularized Ledoit–Wolf Mahalanobis + Cosine-Energy + Weibull EVT open-set rejection |
| Catastrophic forgetting when new defects arrive | Islam (2026) | Replay-free few-shot analytic ridge expansion (`RanPAC`-style) with zero base-weight drift |
| No asymmetric factory inspection cost rule | All three | Cost-sensitive Bayes decision rule for $C_{\text{FN}}:C_{\text{FP}} \in \{1:1, 5:1, 10:1\}$ |
| No low-light / motion-blur robustness test | Islam (2026), Liu & Kato (2026) | Standardized factory degradation suite (`clean`, `low_light`, `motion_blur`, `combined`) |
| No cross-domain validation | Islam (2026) | Train on `Chenab`, test/adapt on `AITEX`, `TILDA-400`, `MVTec AD (Textile)` |
| Internal reporting discrepancies / no rigorous stats | All three | Automated audit script, 5-seed protocol, Holm–Bonferroni, Nadeau–Bengio t-test, `(k+1)/(B+1)` bootstrap p-value floor |

---

## 3. Pre-Specified Statistical Analysis Plan (SAP)

### Primary Hypothesis Family (5 tests, Holm–Bonferroni adjusted $\alpha = 0.05$)
- **H1 (Imbalance-Aware Representation):** `FreqProto_OW_Full` outperforms `Baseline_FixedT_Contrastive` (fixed $T=0.1$) on **Macro-F1** and **Minority-Class F1** across imbalanced splits.
- **H2 (Dual-Domain Frequency Fusion):** `FreqProto_OW_Full` (Spatial + FFT) outperforms `FreqProto_SpatialOnly` on **Macro-F1** (especially periodic/weave defect classes) and under `motion_blur` degradation.
- **H3 (EVT Open-Set Rejection):** `FreqProto_OW` (`Mahalanobis + Energy + Weibull EVT`) outperforms `MSP` and raw `Energy` on **AUROC** and **OSCR**.
- **H4 (Replay-Free Continual Learning):** `FreqProto_Analytic_FSCIL` outperforms `Naive_FineTune` on **Forgetting Rate** (lower is better) and **Base-Novel Harmonic Mean** at $K=5$ shots.
- **H5 (Cross-Domain Generalization — GPU phase):** `FreqProto_OW` trained on `Chenab` achieves superior linear/analytic transfer and lower ECE than `SimCLR-ResNet50` baseline on `AITEX` and `TILDA-400`.

### Statistical Protocol
- **Seeds:** Minimum 5 independent seeds (`42, 43, 44, 45, 46`) for GPU full experiments; 2 seeds (`42, 43`) for CPU smoke verification.
- **Bootstrap Confidence Intervals:** Paired percentile bootstrap ($B = 2{,}000$ on GPU) with exact finite-sample p-value floor $p = (k + 1) / (B + 1)$ (never reporting `p = 0.0000`).
- **Repeated-Split Comparisons:** Nadeau–Bengio corrected resampled $t$-test to account for training-fold overlap.
- **Effect Size:** Paired Cohen's $d$ alongside every primary comparison.
- **Multiple Testing:** Holm–Bonferroni step-down adjustment across the 5 primary hypotheses.
- **Zero-Leakage Guarantee:** All open-set Weibull tail parameters, Mahalanobis covariances, and cost thresholds are fitted strictly on training/calibration folds — never on held-out test or unknown samples.
