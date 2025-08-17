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
      gap: 20px;
    }
    .two-columns > div {
      flex: 1;
    }
    .compact {
      font-size: 0.8em;
      line-height: 1.1;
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

# 🧮 APHQ-ViT: Post-Training Quantization with Average Perturbation Hessian

**🔄 Better Hessian Estimation and MLP Reconstruction for Vision Transformers**

<div class="author-info">
<strong>Authors:</strong> Zhuguanyu Wu, Jiayi Zhang, Jiaxin Chen, Jinyang Guo, Di Huang, Yunhong Wang<br/>
<strong>Affiliations:</strong> Beihang University<br/>
<strong>Venue:</strong> CVPR 2025
</div>

---

## 🚨 The Fundamental Challenge

<div class="two-columns">

<div>

**Vision Transformer Quantization Issues:**
- Significant accuracy drops in PTQ
- Particularly severe at ultra-low bits (3-4 bit)
- Reconstruction-based PTQ fails on ViTs
- Post-GELU activation quantization challenges

</div>

<div>

**Root Causes:**
1. **Inaccurate output importance estimation**
2. **Substantial accuracy degradation** in post-GELU activations
3. **Imbalanced activation distributions** (dense negatives, sparse positives)
4. **Large activation range variations** (up to 40x)

</div>

</div>

<div class="highlight">

**The Problem:** Current Hessian approximations fail for ViTs, and post-GELU activations are hard to quantize effectively

</div>

---

## 💡 Current Hessian Limitations in BRECQ

<div class="equation">

**BRECQ Hessian Approximation:**

$$\mathbb{E}[\mathcal{L}(\hat{\mathbf{W}})] - \mathbb{E}[\mathcal{L}(\mathbf{W})] \approx \sum_i\left((\hat{\mathbf{O}}_i - \mathbf{O}_i) \cdot \frac{\partial \mathcal{L}}{\partial \mathbf{O}_i}\right)^2$$

</div>

<div class="two-columns">

<div>

**Two Critical Approximations:**
1. Hessian ≈ Fisher Information Matrix
2. Diagonal FIM ≈ Squared gradients

**Problems:**
- Only accurate for Cross-Entropy loss
- Fails when model doesn't fit true distribution
- Poor generalization to detection/segmentation

</div>

<div>

**Impact on ViTs:**
- Treats all output tokens equally
- Ignores class token importance
- Misses channel importance variations
- Results in suboptimal quantization

</div>

</div>

<div class="result-box">

**Key Insight:** Need better Hessian estimation without restrictive assumptions!

</div>

---

## 🧮 Average Perturbation Hessian (APH) Solution

<div class="two-columns">

<div>

**Two Fundamental Assumptions:**
- **A.1:** Higher-order derivatives negligible (widely used)
- **A.2:** Diagonal Hessian sufficient (standard practice)

**No additional restrictive assumptions needed!**

</div>

<div>

**Key Innovation - Distillation Loss:**
- Classification: KL divergence on logits
- Detection: KL + Smooth L1 distance
- Property: $\mathcal{L}(\hat{\mathbf{O}}, \mathbf{O}) = 0$ iff $\mathbf{O} = \hat{\mathbf{O}}$

</div>

</div>

---

## 🔧 MLP Reconstruction: Tackling Post-GELU Challenges



<div class="equation">

**Jacobian at Optimal Point:**

$$\bar{\mathbf{J}}^{(\mathbf{O})} = \left. \frac{\partial \mathcal{L}(\hat{\mathbf{O}}, \mathbf{O})}{\partial \hat{\mathbf{O}}} \right|_{\hat{\mathbf{O}}=\mathbf{O}} = 0$$

</div>





**APH Computation:** Perturb by $\Delta\mathbf{O} = 10^{-6}$:
- $\mathbf{O}^+ = \mathbf{O} + \Delta\mathbf{O} \cdot \mathbf{1}$
- $\mathbf{O}^- = \mathbf{O} - \Delta\mathbf{O} \cdot \mathbf{1}$

$$\bar{\mathbf{H}}^{(\mathbf{O}')}_{i,i} = \frac{\bar{\mathbf{J}}_i^{(\mathbf{O}^+)} - \bar{\mathbf{J}}_i^{(\mathbf{O}^-)}}{2 \cdot \Delta\mathbf{O}_i}$$


---

## 📊 APH: Stabilized Hessian Estimation


**Average Perturbation Hessian and APH Loss:**

$$\bar{\mathbf{H}}_{i,i} = \frac{1}{N}\sum_{n=1}^{N} \bar{\mathbf{H}}^{(\mathbf{O}^{(n)})}_{i,i}$$


$$\mathcal{L}_{\mathrm{APH}} = \sum_i \left(\hat{\mathbf{O}}_i - \mathbf{O}_i\right)^2 \cdot \bar{\mathbf{H}}_{i,i}$$

<div class="two-columns">

<div>

**Theoretical Properties:**
- **Theorem 1:** Unbiased estimation
  $\mathbb{E}[\mathcal{L}_{\mathrm{APH}}] = \mathbb{E}[\mathcal{L}_{\mathrm{PH}}]$
- **Theorem 2:** Lower variance
  $\mathrm{Var}[\frac{\partial \mathcal{L}_{\mathrm{APH}}}{\partial \theta}] \leq \mathrm{Var}[\frac{\partial \mathcal{L}_{\mathrm{PH}}}{\partial \theta}]$

</div>

<div>

**Advantages:**
- Direct from definition (no FIM approximation)
- Generalizable to detection/segmentation
- More stable training
- Minimal computational overhead

</div>

</div>

<div class="result-box">

**Key Benefit:** Lower gradient variance → faster convergence and improved stability

</div>

---

## 🔧 MLP Reconstruction: Tackling Post-GELU Challenges

<div class="two-columns">

<div>

**Post-GELU Activation Problems:**
1. **Imbalanced distribution:**
   - Negatives: dense in [-0.17, 0]
   - Positives: sparse distribution
2. **Large range variation:** up to 40x

**Solution: Replace GELU with ReLU**

</div>

<div>

**Why ReLU Works:**
- Avoids dying ReLU (shallow reconstruction)
- Universal approximation capability
- Better distribution balance
- Reduced activation range

</div>

</div>

---

## 🔧 MLP Reconstruction: Tackling Post-GELU Challenges



<div class="equation">

**MLP Reconstruction Loss:**

$$\mathcal{L}_{\mathrm{Direct}} = \left(\mathbf{O}_{\mathrm{GELU}} - \mathbf{O}_{\mathrm{Direct}}\right)^2 \odot \bar{\mathbf{H}}$$

where $\mathbf{O}_{\mathrm{Direct}} = \mathrm{FC2}(\mathrm{ReLU}(\mathrm{FC1}(\mathbf{X})))$

</div>

<div class="formula-box">

**Range Clamping:** Use p-th percentile to constrain range:

$$\mathbf{O}_{\mathrm{clamp}} = \mathrm{FC2}(\mathrm{clamp}(\mathbf{A}_{\mathrm{FC2}}, \mathrm{Quantile}_p(\mathbf{A}_{\mathrm{FC2}})))$$

**Final Loss:** $\mathcal{L}_{\mathrm{Distill}} = \mathcal{L}_{\mathrm{Direct}} + \alpha \cdot \mathcal{L}_{\mathrm{Clamp}}$

</div>

---

## 🎯 APHQ-ViT Framework Overview

<div class="two-columns">

<div>

**Pipeline Steps:**
1. **APH Computation:**
   - Calculate perturbed outputs
   - Compute Jacobians via backprop
   - Average across samples

2. **MLP Reconstruction:**
   - Replace GELU → ReLU
   - Optimize with APH loss
   - Apply range clamping

</div>

<div>

**Quantization Reconstruction:**
- Apply QDrop framework
- Use APH loss for guidance
- Update AdaRound weights

**Key Innovation:**
- Block-wise processing
- Hessian-guided importance
- Distillation-based optimization

</div>

</div>


**Framework Benefits:** Combines improved Hessian estimation with activation-aware reconstruction for superior ViT quantization


---

## 📈 Experimental Results: ImageNet Classification

<div class="two-columns">

<div>

**3-bit W/A Results:**
- **ViT-S:** 63.17% vs 38.31% (QDrop)
- **ViT-B:** 76.31% vs 73.79% (QDrop)
- **DeiT-B:** 76.31% vs 74.32% (QDrop)
- **Swin-B:** 78.14% vs 75.28% (QDrop)

</div>

<div>

**4-bit W/A Results:**
- **ViT-S:** 76.07% vs 67.62% (QDrop)
- **ViT-B:** 82.41% vs 82.02% (QDrop)
- **DeiT-B:** 80.21% vs 79.64% (QDrop)
- **Swin-B:** 83.42% vs 82.79% (QDrop)

</div>

</div>

<div class="result-box">

**Key Achievements:**
- Substantial improvements in 3-bit quantization
- Consistent gains across all ViT architectures
- Using only linear quantizers (hardware-friendly)
- Outperforms specialized quantizers in other methods

</div>

---

## 🚀 Impact and Contributions

<div class="two-columns">

<div>

**Technical Contributions:**
1. **Improved APH Loss:**
   - Eliminates FIM approximation errors
   - Enables task generalization
   - Provides theoretical guarantees

2. **MLP Reconstruction:**
   - Novel GELU→ReLU replacement
   - Addresses activation distribution issues
   - Reduces quantization error

</div>

<div>

**Practical Impact:**
- First to achieve good 3-bit ViT quantization
- Hardware-friendly linear quantizers
- Generalizable across vision tasks
- Minimal computational overhead

</div>

</div>

<div class="highlight">

**Research Significance:** Establishes new foundation for ViT quantization with principled Hessian estimation and activation-aware reconstruction

</div>

---

## 🎯 Key Takeaways

<div class="two-columns">

<div>

**Problem Solved:**
- Inaccurate Hessian estimation in ViT PTQ
- Post-GELU activation quantization challenges
- Poor ultra-low bit performance

**Solution Approach:**
- Average Perturbation Hessian (APH)
- MLP Reconstruction with ReLU
- Distillation-based optimization

</div>

<div>

**Results Achieved:**
- Significant 3-bit quantization improvements
- Consistent gains across ViT architectures
- Hardware-friendly implementation
- Strong theoretical foundation

</div>

</div>

<div class="result-box">

**APHQ-ViT: Setting new standards for Vision Transformer quantization through principled Hessian estimation and smart activation handling!**

</div> 