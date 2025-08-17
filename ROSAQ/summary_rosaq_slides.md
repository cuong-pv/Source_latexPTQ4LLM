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

# 🚀 ROSAQ: Rotation-based Saliency-Aware Weight Quantization for Efficiently Compressing Large Language Models

<div class="author-info">
<strong>Authors:</strong> Junho Yoon, Geom Lee, Donghyeon Jeon, Inho Kang, Seung-Hoon Na<br/>
<strong>Affiliations:</strong> Jeonbuk National University, Naver<br/>
<strong>Venue:</strong> ACL 2025
</div>

---

## 🎯 The Core Challenge

<div class="two-columns">

<div>

**LLM Quantization Problems:**
- **Outliers** in weights and activations
- Widen quantization range
- Increase quantization error
- Limit compression effectiveness

**Traditional Approaches:**
- Rotation-based methods (SpinQuant)
- Scaling-based methods (SmoothQuant)
- Saliency-aware methods (AWQ)

</div>

<div>

**Key Limitation:**
> Existing saliency identification is limited to **original feature space**

**Our Innovation:**
- Identify salient channels in **projected space**
- Use **Principal Component Analysis (PCA)**
- Principal dimensions are naturally **more salient**
- Better saliency-aware quantization

</div>

</div>

---

## 💡 Core Insight: Rotational Invariance

<div class="highlight">

**Rotational Invariance Property:**
Transformer computations remain unchanged under orthogonal transformations

</div>

<div class="equation">
XW = (XR)(R<sup>T</sup>W)
</div>

<div class="compact">

**Where:**
- **X:** Input activation matrix
- **W:** Weight matrix  
- **R:** Rotation matrix (orthonormal vectors)

**Key Insight:** We can transform to a **better space** for identifying salient features without changing the model output!

</div>

---

## 🔄 ROSAQ: Three-Step Framework

<div class="center">

<img src="figures_overview.png" alt="ROSAQ Overview" style="max-width: 80%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;" />

</div>


--- 

## 🔄 ROSAQ: Three-Step Framework

**1. 📊 PCA-based Projection:** Transform to principal component space  
**2. 🎯 Salient Channel Identification:** Select K-largest eigenvalue channels  
**3. ⚖️ Mixed-Precision Quantization:** FP16 for salient, INT3/4 for others

---

## 📊 Step 1: PCA-based Projection

<div class="two-columns">

<div>

**Standard PCA on Calibration Set:**

<div class="equation">
X<sup>T</sup>X = RΛR<sup>T</sup>
</div>

**Where:**
- **R:** Eigenvectors (rotation matrix)
- **Λ:** Eigenvalues (sorted descending)
- **X:** Calibration data matrix

</div>

<div>

**Key Benefits:**
- **Principal dimensions** maximize variance
- **Higher activation magnitudes** in projected space
- **Better saliency identification** than original space
- **Preserves model functionality**

</div>

</div>

**Result:** Salient channels become more dominant and easier to distinguish!

---

## 🎯 Head-wise PCA for Multi-Head Attention

<div class="highlight">

**Innovation:** Apply separate PCA for each attention head

</div>

<div class="compact">

**Motivation:**
- Multi-head attention has head-specific characteristics
- Global PCA may miss head-specific salient features
- Each head focuses on different aspects of input

**Implementation:**
- Separate PCA projection for each head: **R_h**
- Head-specific weight quantization
- Better preservation of attention mechanisms

<div class="equation">
MHSA(Z) ≈ Σ<sub>h=1</sub><sup>H</sup> (H<sub>h</sub>R<sub>h</sub>) Q(R<sub>h</sub><sup>T</sup>W<sub>h</sub><sup>O</sup>)
</div>

</div>

---

## 🎯 Step 2: Salient Channel Identification

<div class="two-columns">

<div>

**Traditional Approach (AWQ):**
- Based on activation magnitude
- In original feature space
- Limited effectiveness

**ROSAQ Approach:**
- Based on **eigenvalue ranking**
- In **PCA-projected space**
- Principal dimensions are inherently salient

</div>

<div>

**Selection Process:**
1. Sort channels by eigenvalues (descending)
2. Select top-K channels as **salient**
3. Remaining channels as **non-salient**
4. K determined by performance trade-off

**Advantage:** Principal components naturally capture the most important variations in data!

</div>

</div>

---

## ⚖️ Step 3: Mixed-Precision Quantization

<div class="highlight">

**Smart Precision Allocation:**
- **FP16** for salient channels (preserve critical information)
- **INT3/INT4** for non-salient channels (aggressive compression)

</div>

<div class="equation">
XW ≈ (XR)[R<sub>S</sub><sup>T</sup>W<sub>S</sub>; Q(R<sub>N</sub><sup>T</sup>W<sub>N</sub>)]
</div>

<div class="compact">

**Implementation Details:**
- **Per-group quantization** with group size = 128
- **W_S:** Salient weight block (FP16)
- **W_N:** Non-salient weight block (INT3/4)
- **Q(·):** Quantization function

**Benefits:** Minimize quantization error for most important features while achieving significant compression

</div>

---

## 📈 Experimental Setup

<div class="two-columns">

<div>

**Models Evaluated:**
- **LLaMA2** (7B, 13B)
- **LLaMA3** (8B)
- **Qwen-2** (7B)

**Quantization Settings:**
- **Per-group quantization** (128 channels)
- **INT3/INT4** for non-salient channels
- **FP16** for salient channels

</div>

<div>

**Evaluation Metrics:**
- **WikiText-2 Perplexity**
- **Zero-shot Common Sense Reasoning**
- **Zero-shot MMLU Benchmark**
- **Inference Speedup**

**Baselines:**
- GPTQ, SpinQuant, AWQ
- **Mixed:** Saliency in original space

</div>

</div>

---

## 🏆 Main Results: INT4 Quantization

<div class="result-box">

**ROSAQ vs. Baselines (INT4)**
- **Competitive** with GPTQ, SpinQuant, AWQ
- **Superior** to original-space saliency (Mixed)
- **Minimal performance degradation**

</div>

<div class="compact">

**Key Findings:**
- ROSAQ shows **slight improvements** over existing methods
- **Consistent performance** across different model families
- **Better saliency identification** through PCA projection
- Validates the effectiveness of **principal component-based saliency**

</div>

---

## 🔥 Aggressive Quantization: INT3 Results

<div class="highlight">

**INT3 Quantization on LLaMA3:**
ROSAQ achieves **highest MMLU results** across various categories!

</div>

<div class="compact">

**Why ROSAQ Excels in Extreme Quantization:**
- **Better saliency identification** becomes more critical
- **Principal components** capture essential information
- **Mixed-precision** preserves critical features
- **Head-wise PCA** maintains attention quality

**Impact:** ROSAQ is particularly effective for **aggressive compression** scenarios where traditional methods struggle.

</div>

---

## ⚡ Performance & Efficiency

<div class="result-box center">

**🚀 2.3x Speedup over FP16**  
**(256 tokens, batch size 64)**

**🏃‍♂️ 2x Speedup**  
**(128 tokens, batch size 128)**

</div>

<div class="compact">

**Efficiency Benefits:**
- **Kernel fusion** optimization
- **Reduced memory footprint**
- **Maintained accuracy** with faster inference
- **Practical deployment** advantages

**Hardware Compatibility:** Works with existing inference frameworks and hardware accelerators

</div>

---

## 🔬 Ablation Studies

<div class="two-columns">

<div>

**Head-wise vs. Global PCA:**
- **Head-wise PCA** reduces perplexity
- Better captures **head-specific** characteristics
- Validates the importance of **attention head specialization**

**PCA vs. Original Space:**
- **PCA-projected** saliency outperforms original space
- Principal dimensions are **naturally more salient**

</div>

<div>

**Salient Channel Analysis:**
- Top eigenvalue channels have **largest magnitudes**
- **Strong correlation** between eigenvalues and importance
- Validates **theoretical motivation**

**Mixed-Precision Benefits:**
- **FP16 for salient** preserves critical information
- **INT3/4 for non-salient** achieves compression
- **Optimal trade-off** between accuracy and efficiency

</div>

</div>

---

## 🎯 Key Technical Innovations

<div class="two-columns">

<div>

**Methodological:**
- **PCA-based saliency identification**
- **Head-wise rotation** for attention layers
- **Mixed-precision quantization** strategy
- **Principal component analysis** for feature importance

</div>

<div>

**Practical:**
- **Rotational invariance** exploitation
- **Kernel fusion** optimization
- **Hardware-friendly** implementation
- **Minimal calibration** data requirement

</div>

</div>

---

## 📊 Visual Evidence

<div class="center">

![Activation Magnitude Comparison](figures_magnitude.pdf)

</div>

<div class="compact center">

**Before vs. After PCA Rotation:**
Salient channels become **more dominant** in PCA-projected space, making them easier to identify and preserve during quantization.

</div>

---

## 🔮 Future Directions & Limitations

<div class="two-columns">

<div>

**Future Work:**
- **Learnable rotation matrices**
- **Dynamic saliency identification**
- **Integration with other compression techniques**
- **Hardware-specific optimizations**

</div>

<div>

**Current Limitations:**
- **Calibration data dependency**
- **PCA computation overhead**
- **Fixed saliency ratio**
- **Limited to linear layers**

</div>

</div>

---

## 📞 Conclusion

<div class="center">

**ROSAQ demonstrates that identifying salient features in the right space is crucial for effective quantization**

</div>

**Key Takeaways:**
✅ **PCA-projected space** better reveals feature importance  
✅ **Head-wise rotation** preserves attention mechanisms  
✅ **Mixed-precision** balances accuracy and compression  
✅ **Particularly effective** for aggressive quantization  
✅ **Practical speedup** with minimal accuracy loss  

**Impact:** First work to leverage principal component analysis for saliency-aware LLM quantization

---

## 🙏 Thank You!

**Questions & Discussion**

**Contact:**
- **Paper:** "ROSAQ: Rotation-based Saliency-Aware Weight Quantization for Efficiently Compressing Large Language Models"
- **Authors:** Junho Yoon, Geom Lee, Donghyeon Jeon, Inho Kang, Seung-Hoon Na
- **Institutions:** Jeonbuk National University, Naver
- **Code:** https://www.github.com/XXX (to be released)

**Key Innovation:** Identifying salient channels in PCA-projected space for better quantization 