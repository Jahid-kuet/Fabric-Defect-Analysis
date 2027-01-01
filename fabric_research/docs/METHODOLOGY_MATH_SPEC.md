# FreqProto-OW: Complete Mathematical Specification

**Full Title:** *Frequency-Guided Hyperspherical Prototype Adaptation for Open-Set and Few-Shot Continual Fabric Defect Recognition*

This document specifies every mathematical component implemented in `src/` with exact notation matching the IEEE manuscript (`paper/main.tex`).

---

## 1. Dual-Domain Feature Representation (`src/frequency_features.py`, `src/model_freqproto.py`)

Given an input RGB fabric image $X \in \mathbb{R}^{3 \times H \times W}$:

### 1.1 Spatial Stream (Frozen Foundation Backbone)
A frozen self-supervised backbone $f_{\theta_{\text{frozen}}}$ (default: `DINOv2-ViT-S/14`, 21M frozen params; CPU verification: `LightweightCPUConvBackbone`) extracts:
- Global representation: $v_s \in \mathbb{R}^{d_s}$ ($d_s = 384$ for DINOv2-S/14, $d_s = 128$ for `cpu_tiny`).
- Spatial patch tokens: $T_s = \{t_1, \dots, t_P\} \in \mathbb{R}^{P \times d_s}$, where $P = H_p \times W_p$.

### 1.2 Parameter-Free 2D-FFT Radial-Azimuthal Frequency Stream
Convert $X$ to luminance $Y = 0.299 R + 0.587 G + 0.114 B$, subtract spatial mean $\tilde{Y} = Y - \bar{Y}$ (removing DC illumination bias), apply a 2D Hann window $W_{\text{Hann}}$, and compute the centered log-magnitude Fourier spectrum:
$$S(u, v) = \log\big(1 + |\mathcal{F}_{\text{shift}}(\tilde{Y} \odot W_{\text{Hann}})|(u, v)\big)$$
In polar coordinates $(r, \phi)$ centered at $(u_0, v_0) = (H/2, W/2)$ with normalized radius $\hat{r} = r / r_{\max} \in [0, 1]$ and angle $\phi \in [0, \pi)$ (using Hermitian symmetry of real-image FFTs):
1. **Radial Energy Profile** ($B_r = 16$ bins): captures yarn pitch and periodic weave harmonics.
   $$e^{\text{rad}}_k = \frac{1}{|\Omega^{\text{rad}}_k|} \sum_{(u,v) \in \Omega^{\text{rad}}_k} S(u,v), \quad k = 1, \dots, B_r$$
2. **Azimuthal Directional Profile** ($B_\phi = 8$ bins): captures warp vs. weft anisotropy (vital for `Pitch Difference`, `Weave Error`, `Gray Stitch`, `Selvet`).
   $$e^{\text{az}}_m = \frac{1}{|\Omega^{\text{az}}_m|} \sum_{(u,v) \in \Omega^{\text{az}}_m} S(u,v), \quad m = 1, \dots, B_\phi$$
3. **Summary Spectral Scalars** ($4$ dims): normalized high-frequency energy ratio ($\hat{r} > 0.5$), mid-frequency energy ratio ($0.2 \le \hat{r} \le 0.5$), normalized spectral Shannon entropy $H(S)$, and azimuthal anisotropy index $\frac{\max_m e^{\text{az}}_m - \min_m e^{\text{az}}_m}{\text{mean}(e^{\text{az}}) + \epsilon}$.

Concatenated spectral descriptor: $v_f = [e^{\text{rad}}; e^{\text{az}}; s_{\text{summary}}] \in \mathbb{R}^{d_f}$ with $d_f = 28$.

### 1.3 Cross-Gated Residual Fusion Adapter ($< 1\text{M}$ trainable params)
Project both streams into a shared embedding space $\mathbb{R}^d$ ($d = 128$):
$$h_s = \phi_s(v_s), \qquad h_f = \phi_f(v_f)$$
where $\phi_s, \phi_f$ are `LayerNorm → Linear → GELU → Dropout → Linear` MLPs. A sample-dependent modality gate balances spatial semantics against periodic frequency cues:
$$g = \sigma\big(W_g [h_s \,;\, h_f] + b_g\big) \in (0, 1)^d$$
$$h_{\text{fused}} = g \odot h_s + (1 - g) \odot h_f$$
$$z = \frac{W_r h_{\text{fused}} + h_{\text{fused}}}{\|W_r h_{\text{fused}} + h_{\text{fused}}\|_2} \in \mathbb{S}^{d-1}$$
- When a fabric is printed/stained, $g$ shifts weight toward spatial semantics ($h_s$).
- When a defect disrupts periodic weave/pitch (`Weave Error`, `Pitch Difference`, `Gray Stitch`), $(1 - g)$ elevates frequency cues ($h_f$).
- Parameter budget for `DINOv2-ViT-S/14` ($d_s=384, d_f=28, d=128$): **~213K trainable parameters** (well under 1M).

---

## 2. Simplex ETF Hyperspherical Prototypes (`src/etf_prototypes.py`)

To prevent minority-class collapse under severe industrial imbalance (e.g., `stain` $> 50\%$ vs. `selvet` $< 10\%$), class prototypes $P = [p_1, \dots, p_C]^\top \in \mathbb{R}^{C \times d}$ ($d \ge C - 1$) are **frozen** at the vertices of a **Simplex Equiangular Tight Frame (ETF)**:
$$P^\top = \sqrt{\frac{C}{C - 1}}\, U \left(I_C - \frac{1}{C}\mathbf{1}_C \mathbf{1}_C^\top\right)$$
where $U \in \mathbb{R}^{d \times C}$ is a random orthonormal matrix ($U^\top U = I_C$) obtained via QR decomposition.

**Geometric Properties (verified in unit tests):**
1. **Unit norm:** $\|p_c\|_2 = 1, \; \forall c \in \{1, \dots, C\}$.
2. **Maximal equiangular separation:** $p_i^\top p_j = -\frac{1}{C - 1}, \; \forall i \ne j$.
3. **Zero-mean balance:** $\sum_{c=1}^C p_c = \mathbf{0}$.

For $C = 2$, $p_1 = u$, $p_2 = -u$ (antipodal unit vectors with $p_1^\top p_2 = -1$).

---

## 3. Class-Frequency-Adaptive Temperature Margin Loss (`src/etf_prototypes.py`)

Let $n_c$ be the training sample count of class $c$, and $N_{\max} = \max_j n_j$. Instead of a single fixed temperature $\tau_0 = 0.1$ (Islam et al., 2026), define:
$$\tau_c = \operatorname{clip}\!\left(\tau_0 \left(\frac{n_c}{N_{\max}}\right)^{\alpha},\; \tau_{\min},\; \tau_{\max}\right), \quad \alpha \ge 0$$
- Majority class ($n_c = N_{\max}$): $\tau_c = \tau_0$.
- Minority class ($n_c \ll N_{\max}$): $\tau_c < \tau_0$, amplifying the angular gradient $1/\tau_c$ so rare classes (`selvet`, `gray_stitch`) form sharper, tighter clusters on $\mathbb{S}^{d-1}$.

With cosine similarity $s_{i,c} = z_i^\top p_c$ and additive cosine margin $m \ge 0$:
$$\tilde{\ell}_{i,c} = \frac{s_{i,c} - m \cdot \mathbb{I}[c = y_i]}{\tau_c}$$
$$\mathcal{L}_{\text{AT-ETF}} = \frac{1}{B}\sum_{i=1}^B \left[-\log \frac{\exp(\tilde{\ell}_{i, y_i})}{\sum_{c=1}^C \exp(\tilde{\ell}_{i,c})} + \lambda_{\text{align}}\big(1 - s_{i, y_i}\big)\right]$$
*(Setting $\alpha = 0$ recovers fixed temperature; setting $m = 0, \lambda_{\text{align}} = 0$ recovers standard cosine cross-entropy.)*

---

## 4. Open-Set Rejection with Weibull EVT & Cost-Sensitive Decision (`src/openset_continual.py`)

On frozen training/calibration embeddings $\{(z_i, y_i)\}$:
1. **Per-class prototype means** $\mu_c = \frac{1}{|\mathcal{I}_c|} \sum_{i \in \mathcal{I}_c} z_i$.
2. **Ledoit–Wolf shrinkage precision matrix** $\hat{\Sigma}^{-1}_{\text{LW}}$ fitted on centered residuals $r_i = z_i - \mu_{y_i}$ (guarantees positive-definiteness even when $n$ is small).
3. **Minimum Mahalanobis distance:**
   $$d_M(z) = \min_{c \in \{1,\dots,C\}} \sqrt{(z - \mu_c)^\top \hat{\Sigma}^{-1}_{\text{LW}} (z - \mu_c)}$$
4. **Cosine-Energy score:**
   $$E(z) = -T_e \log \sum_{c=1}^C \exp(\ell_c(z) / T_e)$$
5. **Standardized Fusion OOD Score** (means/stds computed strictly on calibration set):
   $$S_{\text{OOD}}(z) = w_M \frac{d_M(z) - \bar{d}_M}{\sigma_{d_M}} + (1 - w_M) \frac{E(z) - \bar{E}}{\sigma_E}$$
6. **Weibull EVT Tail Calibration:** Fit a 3-parameter/shifted `weibull_min` distribution to the top $q\%$ tail (e.g., top 20%) of known calibration scores $S_{\text{OOD}}$, yielding calibrated unknown probability $P_{\text{unk}}(z) = F_{\text{Weibull}}(S_{\text{OOD}}(z))$ and rejection threshold $\gamma_{\text{OOD}}$ at target known acceptance rate (e.g., 95% TPR).

### Asymmetric RMG Inspection Cost Rule
Given defect false-negative cost $C_{\text{FN}}$ and false-positive cost $C_{\text{FP}}$ (e.g., $C_{\text{FN}}:C_{\text{FP}} \in \{1:1, 5:1, 10:1\}$), the Bayes-optimal decision threshold on defect probability is:
$$t^* = \frac{C_{\text{FP}}}{C_{\text{FN}} + C_{\text{FP}}}$$
An image is flagged for human QA inspection if **either** $P_{\text{defect}}(x) \ge t^*$ **or** $S_{\text{OOD}}(x) > \gamma_{\text{OOD}}$ (novel/unknown defect).

---

## 5. Replay-Free Few-Shot Class-Incremental Learning (`src/openset_continual.py`)

Inspired by `RanPAC` (McDonnell et al., 2023), adapted with **class-balanced ridge column scaling** to handle few-shot novel classes ($K \in \{1, 5, 10\}$) arriving after a much larger base session:

1. Fix a seeded random projection matrix $W_{\text{rand}} \in \mathbb{R}^{M \times d}$ ($M = 1024$) and compute nonlinear expanded features:
   $$\phi(z) = \operatorname{ReLU}(W_{\text{rand}} z) \in \mathbb{R}^M$$
2. Maintain **only** compact summary statistics (zero stored raw images!):
   - Gram matrix: $G = \sum_{i} \phi(z_i)\phi(z_i)^\top \in \mathbb{R}^{M \times M}$
   - Class feature sums: $b_c = \sum_{y_i = c} \phi(z_i) \in \mathbb{R}^M$, counts $n_c$.
3. When novel classes $\mathcal{C}_{\text{new}}$ arrive with $K$ support shots each:
   - Update $G \leftarrow G + \sum_{j \in \mathcal{D}_{\text{new}}} \phi(z_j)\phi(z_j)^\top$.
   - Add $b_c, n_c$ for each $c \in \mathcal{C}_{\text{new}}$.
4. **Class-Balanced Analytic Ridge Solution:** Form normalized prototype target matrix $\tilde{B} = [\bar{b}_1, \dots, \bar{b}_{C_{\text{seen}}}]$ where $\bar{b}_c = b_c / \max(n_c, 1)$ scaled by mean count $\bar{n}$, and solve:
   $$W = (G + \lambda I_M)^{-1} \tilde{B}$$
   Column-normalize $W$ and score query $z$ via cosine similarity between $W^\top \phi(z)$ (or linear projection $\phi(z)^\top W$).  
   **Memory:** $O(M^2 + M C_{\text{seen}})$ independent of dataset size. **Update time:** milliseconds. **Replay images required:** 0.

---

## 6. Training-Free Patch-Token Prototype XAI (`src/model_freqproto.py`)

Given spatial patch tokens $T_s = [t_1, \dots, t_P] \in \mathbb{R}^{P \times d_s}$ (reshaped to $H_p \times W_p$) and predicted class prototype $p_{\hat{c}} \in \mathbb{S}^{d-1}$, project each patch token through the spatial adapter branch $\phi_s(t_p)$, $L_2$-normalize, and compute:
$$A_{\text{patch}}(p) = \max\!\left(0,\; \frac{\phi_s(t_p)^\top}{\|\phi_s(t_p)\|_2}\, p_{\hat{c}}\right)$$
Reshape $A_{\text{patch}}$ to $[H_p, W_p]$, bilinearly upsample to $[H, W]$, and min-max normalize to $[0, 1]$ to obtain a high-resolution defect saliency map without gradient backpropagation or Grad-CAM.

---

## 7. Algorithms

### Algorithm 1 — FreqProto-OW Base Training
```text
Input: Frozen backbone f_frozen, dataset D_base = {(X_i, y_i)}, classes C_base, epochs E
1. Extract & cache spatial embeddings v_s, patch tokens T_s, and 2D-FFT descriptors v_f.
2. Generate fixed Simplex ETF matrix P ∈ R^{C_base × d}.
3. Compute adaptive temperatures τ_c = clip(τ_0 (n_c / N_max)^α, τ_min, τ_max).
4. For epoch = 1 to E:
     For mini-batch (v_s, v_f, y):
       z, g ← CrossGatedFusionAdapter(v_s, v_f)   // z ∈ S^{d-1}
       L ← AdaptiveTempETFLoss(z, y, P, τ_c, margin m, λ_align)
       Update adapter parameters only (f_frozen remains fixed).
5. Fit OpenSetDetector (Ledoit–Wolf Mahalanobis + Energy + Weibull EVT) on calibration fold.
6. Fit AnalyticContinualLearner (G, b_c, n_c) on base embeddings z_base.
Output: Trained adapter (~213K params), P, OpenSetDetector, AnalyticContinualLearner.
```

### Algorithm 2 — Open-World Inference & Replay-Free Few-Shot Expansion
```text
Inference on query image X:
1. Extract (v_s, T_s, v_f) → z = Adapter(v_s, v_f).
2. Compute known-class probabilities p(c|X) and fused OOD score S_OOD(z).
3. If S_OOD(z) > γ_OOD → Flag "UNKNOWN DEFECT" (+ patch heatmap).
   Else if P_defect(X) >= C_FP / (C_FN + C_FP) → Flag defect class argmax_c p(c|X) (+ patch heatmap).
   Else → "PASS (NORMAL)".

Few-Shot Continual Update when K-shot novel defect class D_new arrives:
1. Extract embeddings z_new = Adapter(D_new)  [NO gradient steps; NO old images!].
2. Compute φ_new = ReLU(W_rand z_new).
3. Update G ← G + φ_new^T φ_new; append b_c, n_c for each new class.
4. Solve W = (G + λ I)^{-1} B_balanced  [< 20 ms].
```
