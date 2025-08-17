---
marp: true
theme: default
class: lead
paginate: true
backgroundColor: #f9f9f9
style: |
    section {
      background: linear-gradient(135deg, #f9f9f9 0%, #e8f5e8 100%);
      color: #333;
      font-family: 'Arial', sans-serif;
      padding: 40px;
    }
    h1, h2 {
      color: #1976d2;
      text-align: center;
    }
    h1 {
      font-size: 2.2em;
      margin-bottom: 30px;
    }
    h2 {
      font-size: 1.8em;
      margin-bottom: 25px;
    }
    .highlight {
      background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
      padding: 15px;
      border-radius: 8px;
      margin: 15px 0;
      border-left: 5px solid #1976d2;
    }
    .formula-box {
      background: #fff3e0;
      padding: 15px;
      border-radius: 8px;
      border: 2px solid #ff9800;
      margin: 15px 0;
      font-family: 'Courier New', monospace;
    }
    .two-columns {
      display: flex;
      gap: 30px;
    }
    .two-columns > div {
      flex: 1;
    }
    .compact {
      font-size: 0.85em;
      line-height: 1.3;
    }
    .center {
      text-align: center;
    }
    .equation {
      background: #f0f9ff;
      padding: 15px;
      border-radius: 8px;
      border-left: 4px solid #3b82f6;
      font-family: 'Times New Roman', serif;
      margin: 15px 0;
    }
    .result-box {
      background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%);
      border: 2px solid #4caf50;
      padding: 20px;
      border-radius: 8px;
      margin: 15px 0;
      font-weight: bold;
    }
    .author-info {
      font-size: 0.9em;
      text-align: center;
      margin-top: 20px;
      color: #666;
    }
    ul li {
      margin: 8px 0;
    }
    strong {
      color: #d32f2f;
    }
---

# 🎯 OSTQuant: Refining Large Language Model Quantization with Orthogonal and Scaling Transformations

**🔄 Better Distribution Fitting for Superior Quantization**

<div class="author-info">
<strong>Authors:</strong> Xing Hu, Yuan Cheng, Dawei Yang, Zukang Xu, Zhihang Yuan, Jiangyong Yu, Chen Xu, Zhixuan Chen, Zhe Jiang, Sifan Zhou<br/>
<strong>Affiliations:</strong> Houmo AI, Nanjing University, Southeast University<br/>
<strong>Venue:</strong> ICLR 2025
</div>

---

## 🚨 The Fundamental Challenge

<div class="two-columns">

<div>

**Current PTQ Limitations:**
- Uneven and heavy-tailed data distributions
- Expanded quantization range
- Reduced bit precision for most values
- Heuristic transformation methods

</div>

<div>

**Key Problems:**
1. **No quantitative metric** to assess quantization difficulty
2. **Limited optimization scope** - only specific regions
3. **Overfitting risks** with small calibration datasets
4. **Lack of theoretical foundation** for transformation design

</div>

</div>

<div class="highlight">

**The Gap:** Existing methods are heuristic and don't optimize distribution across the entire quantization space

</div>

---

## 💡 Introducing QSUR: Quantization Space Utilization Rate

<div class="two-columns">

<div>
<div class="center">
<img src="figs/Fig1_a.png" alt="Data Distribution Challenge" style="max-width: 16%; border-radius: 4px; box-shadow: 0 1px 2px rgba(25, 118, 210, 0.06); margin: 2px;">
</div>
<div class="compact center" style="font-size:0.75em;"><strong>Uneven Distribution</strong></div>
</div>

<div>
<div class="center">
<img src="figs/Fig1_b.png" alt="Distribution Issues" style="max-width: 38%; border-radius: 5px; box-shadow: 0 1px 3px rgba(25, 118, 210, 0.07); margin: 2px;">
</div>
<div class="compact center" style="font-size:0.75em;"><strong>Heavy-Tailed Issues</strong></div>
</div>

</div>

<div class="equation">

**QSUR Definition:** `QSUR_X = V_X / V_{S_X}`

Where V_X = data hypervolume, V_{S_X} = quantization space volume

</div>

<div class="result-box">

**Key Insight:** Higher QSUR correlates with better quantization accuracy!

</div>

---

## 📊 QSUR: The Missing Quantization Metric

<div class="two-columns">

<div>
<div class="center">
<img src="figs/Fig1_c.png" alt="QSUR Visualization" style="max-width: 65%; border-radius: 8px; box-shadow: 0 2px 8px rgba(25, 118, 210, 0.10); margin: 5px;">
</div>
<div class="compact center"><strong>Lower QSUR → Poor Utilization</strong></div>
</div>

<div>
<div class="center">
<img src="figs/Fig1_d.png" alt="QSUR Improvement" style="max-width: 65%; border-radius: 8px; box-shadow: 0 2px 8px rgba(25, 118, 210, 0.10); margin: 5px;">
</div>
<div class="compact center"><strong>Higher QSUR → Better Quantization</strong></div>
</div>

</div>

<div class="two-columns">

<div>

**QSUR Properties:**
- Quantifies data distribution efficiency
- Measures quantization space utilization
- Provides theoretical foundation
- Guides transformation design

</div>

<div>

**Mathematical Foundation:**
- Based on ellipsoid hypervolume
- Considers covariance matrix eigenvalues
- Accounts for principal component analysis
- Enables optimal transformation derivation

</div>

</div>

---

## 🔄 Understanding Linear Transformations

<div class="formula-box">

**Optimal Transformation (Theoretical):**

$$T = c · Λ^{-1/2} Q^T$$


Where:
- Λ = Diagonal matrix of eigenvalues
- Q = Orthogonal matrix of eigenvectors
- c = Arbitrary scalar

</div>

<div class="two-columns">

<div>

**Smooth-based Methods:**
- Use diagonal scaling matrices
- Reduce eigenvalue disparities
- Sensitive to outliers and uneven means
- Limited to specific regions

</div>

<div>

**Rotation-based Methods:**
- Apply orthogonal transformations
- Suppress outliers effectively
- Modify eigenvector matrix Q
- Better with higher dimensionality

</div>

</div>

<div class="highlight">

**OSTQuant Innovation:** Combines both approaches with learnable parameters for global optimization

</div>

---

## 🏗️ OSTQuant Architecture Overview

<div class="two-columns">

<div>
<div class="center">
<img src="figs/ILLMv2-fullyquant.drawio.png" alt="OSTQuant Architecture" style="max-width: 95%; border-radius: 8px; box-shadow: 0 2px 8px rgba(25, 118, 210, 0.10); margin: 5px;">
</div>
</div>

<div>
<div class="highlight">
<strong>Two-Level Optimization:</strong>
</div>

<div class="compact">

**Inter-Block Learning:**
- Global orthogonal transformation R_res
- Scaling matrices for normalization layers
- Propagates through residual paths

**Intra-Block Learning:**  
- Head-wise transformations
- Value & output projection optimization
- FFN layer scaling adjustments
</div>
</div>

</div>

---

## ⚖️ Detailed Orthogonal & Scaling Transformation Framework

<div class="equation">

**Core Decomposition Strategy:**

$$T = ΛO$$

Where **T** combines diagonal scaling (Λ) and orthogonal rotation (O)

</div>

### Mathematical Equivalence Preservation

<div class="formula-box">

**Forward-Backward Transformation:**

$$y = \mathcal{Q}(x W_1 ΛO) \cdot \mathcal{Q}(Λ^{-1}O^T W_2)$$

**Equivalence Proof:**
$$x W_1 (ΛO) (Λ^{-1}O^T) W_2 = x W_1 (ΛΛ^{-1})(OO^T) W_2 = x W_1 I \cdot I W_2 = x W_1 W_2$$

</div>

---

<div class="two-columns">

<div>

### Scaling Component (Λ)

<div class="equation">

**Diagonal Structure:**
$$Λ = \text{diag}(λ_1, λ_2, ..., λ_d)$$
$$λ_i > 0 \text{ ∀i (positive definiteness)}$$

</div>

**Properties:**
- **Eigenvalue adjustment**: Reduces disparities
- **QSUR optimization**: Direct impact on hypervolume  
- **Computational efficiency**: O(d) operations
- **Learnable parameters**: d scaling factors

</div>

<div>

### Orthogonal Component (O)

<div class="equation">

**Stiefel Manifold Constraint:**
$$O \in \text{St}(d,d) = \{O ∈ ℝ^{d×d} : O^T O = I\}$$

</div>

**Properties:**
- **Eigenvector modification**: Principal component rotation
- **Volume preservation**: det(O) = ±1
- **Outlier suppression**: Redistributes variance
- **Learnable parameters**: d(d-1)/2 degrees of freedom

</div>

</div>

---

### Joint Optimization Framework

<div class="equation">

**Product Manifold Optimization:**

$$(\Lambda, O) ∈ ℝ^d_{++} × \text{St}(d,d)$$

**Gradient-Based Updates:**
- **Scaling**: Standard SGD with positivity projection
- **Orthogonal**: RiemannAdam on Stiefel manifold

</div>

---

## 🌐 Inter-Block Learning: Global Transformations

### Residual Path Orthogonal Transformation

<div class="equation">

**Global Rotation Application:**

$$X_{res}^{(i)} = X^{(i)} R_{res}^T$$
$$W_{proj}^{(i)} = R_{res} W_{proj}^{(i)}$$

Where **R_res** ∈ St(d,d) is learned globally across all layers

</div>

---


<div class="formula-box">

**RMSNorm with Learned Scaling:**

$$\text{RMSNorm}(X S_i) = \frac{X S_i}{\sqrt{\text{mean}((X S_i)^2)}} \cdot \gamma_i$$

**Absorption Strategy:**
$$\gamma_i^{new} = \gamma_i^{old} \cdot S_i$$

</div>

<div class="two-columns">

<div>

**Per-Layer Scaling Matrices:**
- **$S^i_{attn}$**: Attention normalization scaling
- **$S^i_{ffn}$**: FFN normalization scaling  
- **Diagonal structure**: $S_i = diag(s_1^i, ..., s_d^i)$
- **Learnable parameters**: d per layer

</div>

<div>

- **Global coherence**: $R_res$ affects all layers uniformly
- **Local adaptation**: $S_i$ provides layer-specific tuning
- **Zero overhead**: Fused into existing parameters
- **QSUR improvement**: Both eigenvalues and eigenvectors

</div>

</div>

---

## 🎯 Intra-Block Learning: Head-wise Transformations

### Multi-Head Attention Detailed Formulation

<div class="equation">

**Value-Output Projection Pair (per head h):**

$$Y^h = P^h \cdot X^h \cdot \mathcal{Q}(W_v^h R_{ov}^h S_{ov}^h) \cdot \mathcal{Q}((S_{ov}^h)^{-1} (R_{ov}^h)^T W_o^h)$$

where $P^h$ is the attention matrix.

**Equivalence Verification:**
$$W_v^h (R_{ov}^h S_{ov}^h) ((S_{ov}^h)^{-1} (R_{ov}^h)^T) W_o^h = W_v^h W_o^h$$

</div>

---

### Query-Key Transformations

<div class="formula-box">

**Post-ROPE Scaling Strategy:**

$$Q^h = \text{ROPE}(X^h W_q^h) \cdot S_{qk}^h$$
$$K^h = \text{ROPE}(X^h W_k^h) \cdot S_{qk}^h$$

**Attention Computation:**
$$\text{Attn}^h = \text{softmax}\left(\frac{Q^h (K^h)^T}{\sqrt{d_{head}}}\right) V^h$$

</div>

### KV Cache Quantization Enhancement

<div class="equation">

**Hadamard-Enhanced Key Caching:**

$$K_{cached}^h = \mathcal{Q}(\text{Hadamard}(K^h \cdot S_{qk}^h))$$
$$V_{cached}^h = \mathcal{Q}(V^h \text{ after transformation})$$

</div>

---

### FFN Layer Scaling Strategy

<div class="formula-box">

**Up-Down Projection Scaling:**

$$\text{FFN}(x) = \mathcal{Q}(x W_{up} S_{up}) \cdot \mathcal{Q}(S_{down}^{-1} W_{down})$$

**Intermediate Activation:**
$$h_{intermediate} = \sigma(\mathcal{Q}(x W_{up} S_{up}))$$

</div>

<div class="compact">

**Per-Head Parameters:**
- **$R_{ov}^h$**: Orthogonal matrix ∈ St(d_head, d_head) per head
- **$S_{ov}^h, S_{qk}^h$**: Diagonal scaling matrices per head  
- **$S_{up}, S_{down}$**: FFN scaling matrices per layer

**Optimization Target:** Maximize QSUR for all intermediate activations and cached values

</div>

---

## 📈 KL-Top Loss: Mathematical Formulation for Limited Data

<div class="two-columns">

<div>
<div class="center">
<img src="figs/token_difference.png" alt="Token Distribution" style="max-width: 85%; border-radius: 8px; box-shadow: 0 2px 8px rgba(25, 118, 210, 0.10); margin: 5px;">
</div>
<div class="compact center"><strong>Long-tail token distribution</strong></div>
</div>

<div class="compact">

**Problem with Standard Cross-Entropy:**<div class="equation">
$$\mathcal{L}_{CE} = -\log p(y_{true})$$
</div>
- Focuses only on single ground-truth label
- Ignores semantic richness in logits
- Prone to overfitting with small calibration sets
</div>

</div>

---

### Mathematical Foundation of KL-Top

<div class="formula-box">

**Standard KL Divergence:**
$$\mathcal{L}_{KL} = \sum_{i=1}^{|V|} p_i \log\left(\frac{p_i}{\hat{p}_i}\right)$$

**KL-Top with Top-k Selection:**
$$\mathcal{L}_{KL\text{-}Top} = \sum_{i \in \mathcal{I}_k} p_i \log\left(\frac{p_i}{\hat{p}_i}\right)$$

Where: $\mathcal{I}_k = \text{argtop-k}(p_1, p_2, ..., p_{|V|})$

</div>

---

### Advantages of KL-Top Approach

<div class="two-columns">

<div>

**Semantic Preservation:**
- Captures top-k most relevant tokens
- Maintains output distribution shape
- Preserves relative token probabilities
- Reduces noise from long-tail tokens

</div>

<div>

**Computational Benefits:**
- **k = 1000** vs |V| ≈ 100K+ vocabulary
- **100× reduction** in computation
- **Efficient top-k operation**
- **Stable gradient flow**

</div>

</div>

<div class="equation">

**Implementation Strategy:**
```python
# Get top-k indices from full precision model
idxs = torch.topk(z_fp, k=1000).indices
# Compute KL divergence only on selected tokens  
loss = (z_fp[idxs] * torch.log(z_fp[idxs] / z_quant[idxs])).sum()
```

</div>

---

## 🏆 Experimental Results: W4A16 Performance

<div class="compact">

| Model | Method | WikiText-2 PPL | Zero-Shot Avg | Performance Gap |
|-------|--------|----------------|---------------|-----------------|
| **LLaMA-3-8B** | FP16 | 6.14 | 68.77 | - |
| | GPTQ | 6.29 | 67.22 | -1.55 |
| | AWQ | 6.28 | 67.85 | -0.92 |
| | QuaRot | 6.18 | 68.31 | -0.46 |
| | **OSTQuant** | **6.15** | **68.48** | **-0.29** |
| **LLaMA-2-13B** | FP16 | 4.88 | 71.45 | - |
| | GPTQ | 4.97 | 69.12 | -2.33 |
| | AWQ | 4.96 | 70.01 | -1.44 |
| | QuaRot | 4.91 | 70.89 | -0.56 |
| | **OSTQuant** | **4.89** | **71.09** | **-0.36** |

</div>

<div class="result-box">

**Retains 99.5%+ of floating-point accuracy across all models!**

</div>

---

## 🚀 Challenging W4A4KV4 Results

<div class="compact">

| Model | Method | WikiText-2 PPL | Zero-Shot Avg | Improvement |
|-------|--------|----------------|---------------|-------------|
| **LLaMA-3-8B** | SmoothQuant | 9.45 | 58.12 | - |
| | QuaRot | 7.23 | 63.89 | +5.77 |
| | SpinQuant | 6.89 | 64.72 | +6.60 |
| | **OSTQuant** | **6.71** | **65.83** | **+7.71** |
| **LLaMA-2-7B** | SmoothQuant | 8.91 | 56.23 | - |
| | QuaRot | 6.45 | 62.45 | +6.22 |
| | SpinQuant | 6.12 | 63.78 | +7.55 |
| | **OSTQuant** | **5.89** | **65.12** | **+8.89** |

</div>

<div class="result-box">

**32% reduction in performance gap compared to SOTA methods!**

</div>

---

## ⚡ Speed and Efficiency Gains

<div class="two-columns">

<div>

**Inference Performance:**
- **2×+ speedup** in inference
- **3.5×+ memory savings**
- Negligible accuracy loss enables 4-bit deployment
- Practical deployment benefits

</div>

<div>

**Training Efficiency:**
- **20 minutes** for 7B/13B models
- **120 minutes** for 30B model
- **5.3× faster** than OmniQuant
- Only 150 iterations needed

</div>

</div>

<div class="center">

| Model Size | OSTQuant Training Time | OmniQuant Time | Speedup |
|------------|------------------------|----------------|---------|
| 7B | 20 min | 90 min | 4.5× |
| 13B | 20 min | 105 min | 5.3× |
| 30B | 120 min | 480 min | 4.0× |

</div>

---

## 🔬 QSUR Validation & Correlation

<div class="two-columns">

<div>
<div class="center">
<img src="figs/qsur_new.jpg" alt="QSUR Correlation" style="max-width: 90%; border-radius: 8px; box-shadow: 0 2px 8px rgba(25, 118, 210, 0.10); margin: 5px;">
</div>
<div class="compact center"><strong>QSUR vs Performance Correlation</strong></div>
</div>

<div class="compact">
**Key Findings:**
- **OSTQuant achieves highest QSUR** among all methods
- **Theoretical predictions confirmed** by experiments
- **QSUR serves as reliable metric** for quantization assessment
- **Validates transformation approach** effectiveness

**Experimental Evidence:**
- Clear positive correlation across all tested methods
- Consistent results across different model sizes
- Confirms QSUR as quantization quality predictor
</div>

</div>

<div class="result-box">

**QSUR successfully predicts quantization performance across all methods**

</div>

<div class="compact">

- **OSTQuant achieves highest QSUR** among all methods
- **Theoretical predictions confirmed** by experimental results
- **QSUR serves as reliable metric** for quantization quality assessment
- **Validates our transformation approach**

</div>

---

## 🧪 Ablation Studies: Component Analysis

<div class="two-columns">

<div>

**Transformation Components (W4A4KV4):**
- **R_res (Global):** +2.1 points improvement
- **R_down (FFN):** +1.8 points improvement  
- **Scaling S:** +0.9 points additional gain
- **Combined:** Best performance

</div>

<div>

**Optimizer Comparison:**
- **RiemannAdam:** Best convergence (150 iter)
- **RiemannSGD:** Requires more iterations
- **CayleySGD:** Needs higher learning rates
- **Learning rate ratio:** 10:1 (Stiefel:Scaling)

</div>

</div>

---

<div class="highlight">

**KL-Top Loss Analysis:**
- **k=1000:** Optimal balance of semantic richness and noise reduction
- **Too small k:** Loss of semantic information
- **Too large k:** Dominated by noise from long-tail distribution

</div>

---

## 🎯 Key Technical Contributions

<div class="highlight">

**1. QSUR Metric:** Novel quantitative measure for quantization difficulty assessment with mathematical foundation

**2. Optimal Transformation Theory:** Mathematical derivation of ideal transformations for maximum space utilization

**3. Learnable Equivalent Pairs:** Orthogonal + scaling transformations with global optimization capability

**4. KL-Top Loss:** Addresses limited calibration data challenge while preserving semantic richness

</div>

<div class="result-box">

**First method to provide theoretical foundation for quantization transformations with practical implementation**

</div>

---

## 🌟 Method Advantages Summary

<div class="two-columns">

<div>

**Theoretical Strengths:**
- **Principled approach** with QSUR metric
- **Mathematical foundation** for transformations
- **Global optimization** across entire space
- **Equivalence preservation** prevents overfitting

</div>

<div>

**Practical Benefits:**
- **Superior accuracy** across all quantization modes
- **Fast training** with minimal iterations
- **Efficient inference** with significant speedups
- **Easy deployment** with no additional overhead

</div>

</div>

<div class="highlight">

**Versatility:** Works effectively for weight-only, weight-activation, and weight-activation-KV quantization modes

</div>

---

## 🔮 Impact & Future Directions

<div class="two-columns">

<div>

**Immediate Impact:**
- **Practical 4-bit deployment** with minimal loss
- **Theoretical framework** for future research
- **Benchmark improvements** across LLaMA family
- **Industry adoption** potential

</div>

<div>

**Future Research:**
- **Extension to other architectures** (Vision Transformers, etc.)
- **Dynamic quantization** during inference
- **Hardware-specific optimizations**
- **Multi-modal model applications**

</div>

</div>

<div class="result-box">

**OSTQuant establishes new standard for theoretically-grounded LLM quantization**

</div>

---

## 🙏 Thank You!

<div class="center">

**Questions & Discussion**

</div>

<div class="author-info">

**Paper:** OSTQuant: Refining Large Language Model Quantization with Orthogonal and Scaling Transformations for Better Distribution Fitting

**Key Innovation:** QSUR metric + learnable equivalent transformation pairs achieving 99.5%+ accuracy retention

**Code:** https://github.com/BrotherHappy/OSTQuant

</div>

<div class="result-box">

**Remember:** Better distribution fitting = Better quantization! 🎯

</div> 