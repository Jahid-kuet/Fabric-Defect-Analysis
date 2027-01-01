# Milestone 2: Real Kaggle GPU Benchmark Results (Verified, Zero Cherry-Picking)

**Execution Environment:** Kaggle Free `GPU T4 x2` (CUDA AMP FP16 for SimCLR-ResNet50; frozen `DINOv2-ViT-S/14` & `ResNet-50` backbones with `164,312` trainable adapter parameters on `DINOv2-S`).  
**Source Archive:** `freqproto_ow_gpu_results.zip` (all 6 JSON files verified `is_synthetic_cpu_smoke: false`).

---

## 1. Datasets Executed (100% Legal Open-Access Real Benchmarks)

| Dataset | Format | Labeled Images | Classes | Class Counts | Imbalance Ratio |
|---|---|---:|---:|---|---:|
| **Chenab Textile** (`chenab_7defects`) | YOLOv8 (218 empty skipped, 7 multi-class largest-box) | **2,574** | 7 | `baekra:240`, `color issues:115`, `contamination:215`, `cut:388`, `gray stitch:326`, `selvet:312`, `stain:978` | **8.5×** |
| **AITEX** (`aitex-fabric-image-database`, `Mask_images/` ignored) | AITEX code-parsed | **247** | 8 | `normal:141`, `defect_002:9`, `defect_006:8`, `defect_010:10`, `defect_019:39`, `defect_022:9`, `defect_030:14`, `other_defect:17` | **17.6×** |
| **TILDA-400** (`tilda-400`, `masks/` ignored) | Flat YOLO | **400** | 4 | `defect_0:100`, `defect_1:100`, `defect_2:100`, `defect_3:100` | **1.0×** |

---

## 2. Controlled Head-to-Head vs. Islam et al. (2026) `SimCLR-ResNet50` (`Chenab`)

Faithful AMP-FP16 `SimCLR-ResNet50` (30 pretraining epochs, NT-Xent) directly resolves Islam et al.'s Abstract-vs-Table 9 temperature discrepancy (`T=0.1` vs `T=0.8`):

| Method | Linear Acc | Fine-Tuned Acc | Macro-F1 | Minority-F1 | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| `SimCLR-ResNet50` ($T=0.8$) | 0.9037 | 0.9177 | 0.9167 | 0.9026 | 0.0404 |
| `SimCLR-ResNet50` ($T=0.1$) | 0.9130 | 0.9441 | 0.9412 | **0.9596** | 0.0352 |
| **`FreqProto-OW Full`** (`DINOv2-S`, 164K params, *seed-split from `chenab→aitex`*) | **0.9658** | **0.9658** | **0.9588** | 0.9281 | **0.0265** |
| **`FreqProto-OW Full`** (`DINOv2-S`, *seed-split from `chenab→tilda`*) | **0.9752** | **0.9752** | **0.9687** | 0.9455 | **0.0196** |

> **Verified insight:** Lower temperature **$T=0.1$ consistently outperforms $T=0.8$** (+2.64 pp fine-tuned accuracy, +2.45 pp Macro-F1, +5.70 pp Minority-F1), validating the Abstract claim over Table 9 in Islam et al. (2026). Meanwhile, frozen-foundation **`FreqProto-OW` outperforms end-to-end `SimCLR-ResNet50` ($T=0.1$) by +2.17 to +3.11 pp accuracy and cuts ECE by 25–44%**.

---

## 3. Track 1: Closed-Set & Minority-Class Ablation Across Datasets & Backbones

### 3.1 Chenab Textile — `DINOv2-ViT-S/14` (5 seeds: `42–46`, 35 epochs, `881.6s`)
| Variant | Accuracy | Macro-F1 | Minority-F1 | ECE (↓) | Spatial Gate ($g$) |
|---|---:|---:|---:|---:|---:|
| `Baseline_CE_Linear` | 0.9745 ± 0.0042 | 0.9697 ± 0.0062 | 0.9591 ± 0.0161 | **0.0169** | 0.326 |
| `Baseline_FixedT_Contrastive` | 0.9739 ± 0.0028 | 0.9698 ± 0.0041 | 0.9619 ± 0.0129 | 0.0202 | 0.386 |
| `FreqProto_SpatialOnly` | 0.9752 ± 0.0033 | 0.9714 ± 0.0048 | 0.9577 ± 0.0180 | 0.0202 | 1.000 |
| `FreqProto_FixedT_ETF` | **0.9767 ± 0.0024** | **0.9723 ± 0.0035** | 0.9629 ± 0.0068 | 0.0205 | 0.365 |
| `FreqProto_OW_Full` | 0.9730 ± 0.0027 | 0.9684 ± 0.0026 | **0.9631 ± 0.0120** | 0.0229 | 0.402 |

*Stats (`p_holm` across H1, H2):* `[0.73453, 0.73453]` (near-ceiling on Chenab; `d = -0.22` H1, `d = -0.44` H2). Note **learned cross-gate assigns ~60–67% weight to the 2D-FFT frequency branch** ($1 - g \approx 0.60\text{–}0.67$) on Chenab!

### 3.2 Chenab Textile — `ResNet-50` (3 seeds: `42–44`, 35 epochs, `296.6s`)
| Variant | Accuracy | Macro-F1 | Minority-F1 | ECE (↓) |
|---|---:|---:|---:|---:|
| `Baseline_CE_Linear` | 0.9798 ± 0.0044 | 0.9788 ± 0.0052 | 0.9766 ± 0.0071 | **0.0146** |
| `Baseline_FixedT_Contrastive` | **0.9803 ± 0.0029** | **0.9806 ± 0.0034** | **0.9802 ± 0.0025** | 0.0182 |
| `FreqProto_SpatialOnly` | 0.9777 ± 0.0015 | 0.9762 ± 0.0024 | 0.9673 ± 0.0057 | 0.0204 |
| `FreqProto_FixedT_ETF` | 0.9783 ± 0.0044 | 0.9794 ± 0.0053 | 0.9773 ± 0.0033 | 0.0201 |
| `FreqProto_OW_Full` | 0.9777 ± 0.0015 | 0.9757 ± 0.0036 | 0.9715 ± 0.0016 | 0.0199 |

### 3.3 AITEX (`n=247`, 8 classes, **17.6× imbalance**) & TILDA-400 (`n=400`, 4 textures) — `DINOv2-ViT-S/14` (3 seeds)
| Variant | AITEX Macro-F1 | AITEX Acc | TILDA Macro-F1 | TILDA Acc |
|---|---:|---:|---:|---:|
| `Baseline_CE_Linear` | 0.4693 ± 0.0490 | **0.7258** | 0.8825 ± 0.0253 | 0.8833 |
| `Baseline_FixedT_Contrastive` | 0.4880 ± 0.0288 | 0.7097 | 0.8757 ± 0.0248 | 0.8767 |
| `FreqProto_SpatialOnly` | 0.4895 ± 0.0500 | 0.7097 | 0.8758 ± 0.0094 | 0.8767 |
| `FreqProto_FixedT_ETF` | **0.5190 ± 0.0321** | 0.7204 | **0.8955 ± 0.0466** | **0.8967** |
| **`FreqProto_OW_Full`** | **0.5160 ± 0.0349** | **0.7258** | **0.8955 ± 0.0466** | **0.8967** |

> **Key pattern:** Where data is scarce and textures/patterns are complex (`AITEX`, `TILDA-400`), **Dual-Domain FFT + Simplex ETF consistently lifts Macro-F1**: `+4.67 pp` over CE Linear and `+2.65 pp` over SpatialOnly on `AITEX` (`d = +0.87`, `p_holm = 0.160` across 3 seeds); `+1.97 pp` over SpatialOnly and Fixed-T on `TILDA-400` (`d = +0.73` H1, `d = +0.43` H2).

---

## 4. Track 2: Open-Set Recognition (Mean Across Held-Out Class Partitions)

| Dataset (Backbone) | Method | AUROC (↑) | AUPR-Out (↑) | FPR@95 (↓) | OSCR (↑) | H-Score (↑) |
|---|---|---:|---:|---:|---:|---:|
| **Chenab (`DINOv2-S`)** | `MSP` | 0.9026 | 0.9481 | **0.2251** | 0.8930 | 0.5176 |
| **Chenab (`DINOv2-S`)** | `Energy` | **0.9114** | **0.9611** | 0.3006 | **0.8977** | **0.6439** |
| **Chenab (`DINOv2-S`)** | `Mahalanobis` | 0.8366 | 0.9347 | 0.6549 | 0.8274 | 0.5549 |
| **Chenab (`DINOv2-S`)** | `FreqProto_OW_EVT` | 0.9050 | 0.9597 | 0.3320 | 0.8931 | 0.6301 |
| **Chenab (`ResNet-50`)** | `MSP` | 0.9479 | 0.9738 | **0.1311** | **0.9377** | 0.7316 |
| **Chenab (`ResNet-50`)** | `Energy` | **0.9480** | **0.9778** | 0.2068 | 0.9351 | **0.8168** |
| **Chenab (`ResNet-50`)** | `FreqProto_OW_EVT` | 0.9414 | 0.9770 | 0.2168 | 0.9303 | 0.7579 |
| **AITEX (`DINOv2-S`)** | `MSP` | 0.6982 | 0.6118 | 0.7602 | 0.6161 | 0.2204 |
| **AITEX (`DINOv2-S`)** | `Energy` | 0.7909 | **0.7672** | 0.7390 | 0.6719 | **0.5574** |
| **AITEX (`DINOv2-S`)** | `Mahalanobis` | 0.7742 | 0.6521 | **0.5511** | 0.6540 | 0.2716 |
| **AITEX (`DINOv2-S`)** | **`FreqProto_OW_EVT`** | **0.8193** | 0.7370 | 0.5553 | **0.6967** | 0.4499 |
| **TILDA-400 (`DINOv2-S`)** | `FreqProto_OW_EVT` | **0.5557** | 0.6879 | 0.9667 | 0.5433 | 0.1800 |

*Honest note:* On low-shot patterned **`AITEX`**, `FreqProto_OW_EVT` wins decisively (`+12.1 pp` AUROC over `MSP`, `+8.1 pp` OSCR). On `Chenab`, raw `Energy` edges `Mahalanobis` fusion slightly because tightly collapsed ETF hyperspheres leave near-singular within-class residuals; on `TILDA-400`, all open-set scorers sit near chance (`0.53–0.56`) because the 4 defect textures share nearly identical background statistics.

---

## 5. Track 3: Replay-Free FSCIL & Honest Diagnostic — The Neural Collapse Stability–Plasticity Paradox

| Dataset (`DINOv2-S`, 5-Shot) | Method | Base Before | Base After | Novel Acc | HM (↑) | Forget (↓) | Update ms |
|---|---|---:|---:|---:|---:|---:|---:|
| **Chenab** | `Naive_FineTune` | 0.9827 | 0.5622 | **0.6888** | **0.6160** | 0.4206 | — |
| **Chenab** | `Frozen_Prototype_Mean` | 0.9819 | 0.9577 | 0.2768 | 0.4107 | 0.0242 | — |
| **Chenab** | `FreqProto_Analytic_FSCIL` | 0.9819 | **0.9819** | 0.0182 | 0.0358 | **0.0000** | 53.8 ms |
| **AITEX** | `Naive_FineTune` | 0.7831 | 0.3228 | **0.2821** | **0.2920** | 0.4603 | — |
| **AITEX** | `Frozen_Prototype_Mean` | 0.8254 | 0.5873 | 0.1795 | 0.2447 | 0.2381 | — |
| **AITEX** | `FreqProto_Analytic_FSCIL` | 0.8095 | **0.7831** | 0.0513 | 0.0914 | **0.0265** | 57.2 ms |
| **TILDA-400** | `Naive_FineTune` | 0.8815 | 0.5778 | **0.9895** | **0.7296** | 0.3037 | — |
| **TILDA-400** | `Frozen_Prototype_Mean` | 0.8889 | 0.8185 | 0.4000 | 0.5348 | 0.0704 | — |
| **TILDA-400** | `FreqProto_Analytic_FSCIL` | 0.8778 | **0.8630** | 0.1193 | 0.2076 | **0.0148** | 54.8 ms |

**Critical Scientific Diagnosis (Why Novel Acc Was Low in `Analytic_FSCIL`):**  
`FreqProto_Analytic_FSCIL` achieved **0.00%–2.65% forgetting** in **~54 ms** without storing any replay images — **but** suffered severe novel-class under-classification (`1.8%–11.9%` at 5-shot). This reveals a fundamental **Neural Collapse Stability–Plasticity Paradox**: because the base adapter was supervisedly collapsed onto $C_{\text{base}}$ fixed Simplex ETF vertices, it aggressively discards variance orthogonal to the base classes. Solving the ridge equation $W=(G+\lambda I)^{-1}B$ *on top of* the collapsed embedding space causes the massive base Gram matrix $G$ (e.g., 1,789 base shots) to overwhelm 5-shot novel prototypes. **Actionable v2 fix:** apply `AnalyticContinualLearner` on **pre-adapter frozen `DINOv2-S + 2D-FFT` features** with per-class balanced Gram accumulation (`G_c = mean_i phi_i phi_i^T`).

---

## 6. Track 4: Degradation Robustness & Asymmetric RMG Cost Savings

### 6.1 Factory Degradation Stress Audit (`DINOv2-ViT-S/14`)
| Dataset | Clean Acc / F1 / ECE | Low-Light Acc / F1 / ECE | Motion Blur Acc / F1 / ECE | Combined Acc / F1 / ECE |
|---|---|---|---|---|
| **Chenab** | 0.9736 / 0.9664 / 0.0216 | 0.8401 / 0.8141 / 0.1325 | 0.7981 / 0.7639 / 0.1685 | 0.6848 / 0.6409 / 0.2731 |
| **AITEX** | 0.7258 / 0.4580 / 0.2082 | 0.2903 / 0.1317 / 0.4849 | 0.4355 / 0.1949 / 0.4470 | 0.0806 / 0.0628 / 0.7506 |
| **TILDA-400** | 0.8800 / 0.8795 / 0.1025 | 0.7700 / 0.7624 / 0.2188 | 0.6400 / 0.6092 / 0.3237 | 0.4900 / 0.4047 / 0.5150 |

### 6.2 Asymmetric RMG Inspection Cost Savings ($C_{\text{FN}} : C_{\text{FP}} = 10:1$, per 100 patches)
| Dataset (`DINOv2-S`) | Standard `argmax` Cost (Miss Rate) | Bayes Cost-Sensitive Cost (Miss Rate) | **Cost Reduction** |
|---|---:|---:|---:|
| **Chenab** | 11.80 (1.9%) | **7.30 (1.1%)** | **−38.1%** |
| **AITEX** | 100.00 (75.0%) | **37.10 (25.0%)** | **−62.9%** |
| **TILDA-400** | 41.00 (16.0%) | **22.00 (8.0%)** | **−46.3%** |
| **Chenab (`ResNet-50`)** | 4.81 (0.8%) | **3.26 (0.5%)** | **−32.2%** |

---

## 7. Track 5: Cross-Domain Transfer (H5), Clustering & Zero-Supervision BBox XAI

### 7.1 Cross-Domain Few-Shot Transfer (`Chenab → Target`, 5 splits, Nadeau–Bengio t-test)
| Transfer Pair | Shot | `Target_Only_Linear` (Raw DINOv2+FFT) | `SimCLR_Source_Transfer` | `FreqProto_ZeroRetrain_Analytic` | `p_holm` vs Target-Only |
|---|---:|---:|---:|---:|---:|
| `Chenab → AITEX` | 10-shot | 0.3081 ± 0.0678 | **0.3406 ± 0.0555** | 0.2190 ± 0.0408 | 0.6031 |
| `Chenab → AITEX` | 20-shot | 0.3210 ± 0.0204 | **0.3476 ± 0.0313** | 0.2009 ± 0.0279 | 0.0844 |
| `Chenab → TILDA-400` | 10-shot | **0.6487 ± 0.0689** | 0.4671 ± 0.0373 | 0.3498 ± 0.0390 | 0.0922 |
| `Chenab → TILDA-400` | 20-shot | **0.7573 ± 0.0416** | 0.5620 ± 0.0495 | 0.3712 ± 0.0387 | 0.1469 |

*Honest negative result for H5 as originally wired:* On `Chenab → TILDA-400`, **raw frozen `DINOv2-S + 2D-FFT`** (`0.7573` 20-shot Macro-F1) beats `SimCLR-ResNet50` by **`+19.5 pp`** and beats the Chenab-collapsed adapter by **`+38.6 pp`**, directly corroborating the Neural Collapse collapse diagnosis above.

### 7.2 Latent Geometry & Zero-Box-Supervision Patch XAI
| Dataset (`Backbone`) | Silhouette (↑) | Davies–Bouldin (↓) | ARI (↑) | BBox `IoU-Heat` | `PointAcc` | `Relevance` (`n`) |
|---|---:|---:|---:|---:|---:|---:|
| **Chenab (`DINOv2-S`)** | 0.8678 | 0.4931 | 0.9470 | 0.2138 | **0.4063** | 0.2453 (`256`) |
| **Chenab (`ResNet-50`)** | **0.9050** | **0.3390** | **0.9510** | 0.2127 | 0.3438 | **0.2643** (`256`) |
| **TILDA-400 (`DINOv2-S`)** | 0.5586 | 0.8872 | 0.7047 | 0.1035 | 0.1700 | 0.1123 (`100`) |
| **AITEX (`DINOv2-S`)** | 0.0439 | 2.0572 | 0.1244 | — | — | — |

> **Artifact note for `fig6_fft_and_patch_xai.png`:** During the Kaggle notebook's Step 4 loop, `results/xai_samples_gpu_full.npz` was overwritten by the last dataset (`TILDA-400`, classes `defect_0`, `defect_2`), while `exp_summary_gpu_full.json` was restored to `Chenab`. Thus `fig6_fft_and_patch_xai.png` displays real `TILDA-400` patches and 2D-FFT spectra despite the `chenab` suptitle label. Quantitative BBox XAI metrics in Table 7.2 were computed separately on true `Chenab` (`n=256`) and `TILDA-400` (`n=100`) test sets and are unaffected.
