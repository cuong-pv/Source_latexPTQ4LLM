---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  .highlight {
    background-color: #ffeb3b;
    padding: 10px;
    border-radius: 5px;
    margin: 10px 0;
  }
  .formula {
    background-color: #e8f5e8;
    padding: 15px;
    border-radius: 8px;
    margin: 15px 0;
    border-left: 4px solid #4caf50;
  }
  .two-columns {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 40px;
    align-items: start;
  }
  .compact {
    font-size: 0.85em;
    line-height: 1.3;
  }
  h1 { color: #1976d2; }
  h2 { color: #388e3c; }
  h3 { color: #f57c00; }
  .author { font-size: 0.9em; color: #666; }
  .highlight-box { background: #f0f8ff; padding: 15px; border-radius: 8px; margin: 10px 0; }
---

# PTQ1.61: Push the Real Limit of Extremely Low-Bit Post-Training Quantization Methods for Large Language Models

<div class="author">

**Authors:** Jiaqi Zhao, Miao Zhang, Ming Wang, Yuzhang Shang, Kaihao Zhang, Weili Guan, Yaowei Wang, Min Zhang

**Affiliations:** 
- Harbin Institute of Technology (Shenzhen)
- Illinois Institute of Technology

**Contact:** jiaqizhao0455@outlook.com, 190110509@stu.hit.edu.cn

**Code:** https://github.com/zjq0455/PTQ1.61

</div>

---

## Problem Statement

<div class="highlight-box">

**Challenge:** Existing sub 2-bit PTQ methods fail to achieve true extremely low-bit quantization due to memory overhead from unstructured masks

</div>

<div class="two-columns">

**Current Issues with PB-LLM & BiLLM:**
- **Memory Overhead:** Unstructured fine-grained masks require 1+ bits per weight
- **Actual Bit-width:** PB-LLM = 2.7 bits, BiLLM = 2.1 bits (not sub 2-bit!)
- **Scaling Factor Limitations:** Analytically derived factors ignore row-wise dependencies
- **Angular Biases:** Magnitude-focused approaches miss directional gaps

**Performance Gap:**
- Severe degradation at extremely low-bit quantization
- Scattered salient weight distribution unsuitable for per-channel PTQ
- Pretrained models not optimized for quantization

</div>

<div class="highlight">

**Our Goal:** First truly sub 2-bit PTQ method with real 1.61-bit effective quantization

</div>

---

## Overview: PTQ1.61 Framework

<div class="highlight-box">

**Available Visualization:** `PTQ1.61.pdf` showing complete quantization pipeline

</div>

<div class="highlight">

**Key Innovation:** 1.61-bit quantization through structured masking, block-wise optimization, and quantization preprocessing

</div>

<div class="compact">

**Three Core Components:**
1. **One-dimensional Structured Mask:** Based on input activations (0.0002-bit overhead)
2. **Block-wise Scaling Optimization:** Consider row-wise dependencies and angular biases
3. **Quantization Preprocessing:** Transform weight distribution for better per-channel PTQ

**Quantization Strategy:**
- Salient channels (20%): 4-bit quantization
- Non-salient weights (80%): Binarization with learned scaling factors
- **Total effective bit-width:** 1.61 bits per weight

</div>

---

## Mathematical Foundation: Quantization Error Analysis

<div class="formula">

**Quantization Error Decomposition:**
$$\mathcal{E} = | \mathbf{X} \mathbf{W}_{q}^{T} -\mathbf{X} \mathbf{W}^{T} | = | \mathbf{X}( \mathbf{W}_{q}^{T} -\mathbf{W}^{T}) |$$

**Upper Bound Analysis:**
$$\mathcal{E} \leq  \sum_{i=1}^{m} (|x_i| \sum_{j=1}^{n}| w_{i,j}^{q}-w_{i,j}|)$$

**Key Insight:** Upper bound significantly affected by input activation magnitude (1000× larger than weights)

**Binarization Formula:**
$$\text{sign}(\mathbf{W}) = \begin{cases}
+1, & \mathbf{W} \geq 0 \\
-1, & \mathbf{W}<0
\end{cases}, \quad \mathbf{W}_{b} = \alpha \text{sign}(\mathbf{W})$$

</div>

---

## Method 1: One-Dimensional Structured Mask

<div class="highlight-box">

**Available Visualizations:** `magnitude-comparison.pdf`, `mask-comparison.pdf` showing activation vs weight patterns

</div>

<div class="two-columns">

**Key Discovery:**
- Input activations exhibit clear channel-wise patterns
- Top-20% activation channels have ~1000× larger magnitude
- Weight distribution is chaotic and scattered
- Channel-wise preservation more effective than unstructured masking

**Structured Mask Design:**
- Preserve top-20% salient channels at 4-bit
- Based on channel-wise magnitude of input activations
- One-dimensional mask: only 0.0002-bit overhead
- Compressible unlike unstructured fine-grained masks

</div>

<div class="formula">

**Bit-width Calculation:**
$$b = 1 \times r_b + b_{salient} \times (1-r_b) + b_{index} + b_{additional}$$
$$b = 1.6 + 0.0002 + 0.008 \approx 1.61 \text{ bits}$$

</div>

---

## Method 2: Block-wise Scaling Factors Optimization

<div class="highlight-box">

**Innovation:** First to consider both row-wise dependencies and angular biases in extremely low-bit PTQ

</div>

<div class="formula">

**Joint Distance Metric:**
$$\mathbb{E}(f_1,f_2) = \lVert f_1-f_2 \rVert_2 + \mathcal{D}_{NLC}(f_1,f_2)$$

**Negative Log Cosine Similarity:**
$$\mathcal{D}_{NLC}(f_1,f_2) = -\log(\mathcal{C}(f_1,f_2))$$

**Optimization Objective:**
$$\operatorname*{argmin}_{{\alpha}_s^{*},{\alpha}_r^{*}}(\mathbb{E}(\mathcal{F}(\mathbf{X},\mathbf{W}),\mathcal{F}(\mathbf{X}_{q},\mathbf{W}_q^{'}))+ \mathbb{E}(\mathcal{F}(\mathbf{X}_q,\mathbf{W}),\mathcal{F}(\mathbf{X}_{q},\mathbf{W}_q^{'})))$$

</div>

<div class="compact">

**Two-Branch Pipeline:**
- **Branch 1:** Mitigate quantization error propagation
- **Branch 2:** Quantify output distinction for same inputs
- **$\alpha_s$, $\alpha_r$:** Scaling factors for magnitude and angular biases

</div>

---

## Method 3: Quantization Preprocessing Paradigm

<div class="highlight-box">

**Available Visualization:** `distribution-all.pdf` showing weight distribution transformation

</div>

<div class="two-columns">

**Problem with Pretrained Models:**
- Scattered salient weight distribution
- Not amenable to per-channel quantization
- Row-wise scaling factors affected by random distribution
- Significant quantization errors in per-channel schemes

**Restorative LoRA Solution:**
- Transform scattered weights to row-wise concentrated pattern
- Use RedPajama pre-training dataset
- Lightweight LoRA with rank 32, 10K steps
- Restore quantized model performance while improving distribution

</div>

<div class="highlight-box">

**Novel Paradigm:** Instead of optimizing quantization methods, transform the model to be more quantization-friendly

</div>

---

## Algorithm: Complete PTQ1.61 Pipeline

<div class="compact">

**Step 1: Quantization Preprocessing**
- Apply lightweight restorative LoRA on pre-training data
- Transform weight distribution to row-wise concentrated pattern
- Maintain model performance while improving quantization amenability

**Step 2: Structured Mask Generation**
- Analyze input activation channel-wise magnitudes
- Select top-20% channels as salient (4-bit preservation)
- Create one-dimensional mask with 0.0002-bit overhead

**Step 3: Block-wise Optimization**
- Initialize scaling factors: $\alpha_w = \frac{\lVert w \rVert_1}{n_w}$
- Optimize with joint MSE + cosine similarity loss
- Consider both magnitude gaps and angular biases
- 20 epochs, AdamW optimizer, learning rates 5e-4/1e-3

**Step 4: Quantization Application**
- Salient channels: 4-bit uniform quantization
- Non-salient weights: Binarization with learned scaling factors
- Final model: 1.61-bit effective quantization

</div>

---

## Experimental Setup

<div class="compact">

**Models Evaluated:**
- **LLaMA Family:** LLaMA-1 (7B, 13B, 30B, 65B), LLaMA-2 (7B, 13B, 70B), LLaMA-3 (8B, 70B)
- **OPT Family:** OPT-2.7B, OPT-6.7B, OPT-13B

**Baseline Methods:**
- **Extremely Low-bit:** PB-LLM (1.7+1 bit), BiLLM (1+1.1 bit)
- **2-bit PTQ:** OmniQuant, AWQ, QuIP, GPTQ

**Evaluation Datasets:**
- **Language Generation:** WikiText-2, C4 (perplexity)
- **Reasoning:** PIQA, ARC-e/c, HellaSwag, Winogrande, RACE, LAMBADA
- **Complex Tasks:** MMLU, GSM8K, LongBench

**Training Setup:**
- Calibration: 128 random 2048-token segments from WikiText-2
- Hardware: 2× NVIDIA A800 GPUs
- Preprocessing dataset: RedPajama

</div>

---

## Results: Main Performance Comparison

<div class="highlight-box">

**Outstanding Performance: First True Sub 2-bit PTQ (WikiText-2 Perplexity)**

</div>

<div class="compact">

| Model | Method | Bits | PPL | Performance Gap |
|-------|--------|------|-----|-----------------|
| **LLaMA-1-7B** | PB-LLM | 1.7(+1) | 102.19 | - |
| | BiLLM | 1(+1.1) | 35.04 | - |
| | **PTQ1.61** | **1.61** | **12.50** | **64% better** |
| **LLaMA-1-13B** | PB-LLM | 1.7(+1) | 48.11 | - |
| | BiLLM | 1(+1.1) | 15.14 | - |
| | **PTQ1.61** | **1.61** | **9.67** | **36% better** |
| **LLaMA-3-70B** | BiLLM | 1(+1.1) | 89.91 | - |
| | **PTQ1.61** | **1.61** | **28.26** | **69% better** |

</div>

<div class="highlight">

**Key Achievement:** Consistent superiority across all model sizes with truly sub 2-bit quantization

</div>

---

## Results: Comprehensive Comparison

<div class="compact">

**C4 Dataset Performance:**

| Model | OmniQuant (2-bit) | BiLLM (1+1.1) | **PTQ1.61 (1.61)** |
|-------|-------------------|---------------|---------------------|
| LLaMA-1-7B | 24.89 | 33.64 | **17.13** |
| LLaMA-1-13B | 18.31 | 14.75 | **13.51** |
| LLaMA-2-70B | 12.28 | 13.84 | **12.63** |
| LLaMA-3-8B | 2.4e3 | 48.26 | **33.82** |

**Zero-shot Reasoning (Average Accuracy):**

| Model | BiLLM | **PTQ1.61** | Improvement |
|-------|-------|-------------|-------------|
| LLaMA-1-7B | 36.00% | **41.14%** | +5.14% |
| LLaMA-1-13B | 44.98% | **46.56%** | +1.58% |
| LLaMA-2-13B | 41.00% | **44.72%** | +3.72% |

</div>

<div class="highlight-box">

**Breakthrough:** Outperforms 2-bit methods while using only 1.61 bits!

</div>

---

## Results: Ablation Studies

<div class="two-columns">

**Component Analysis (LLaMA-13B):**
| Components | WikiText2 | C4 |
|------------|-----------|-----|
| Baseline | 14664 | 11377 |
| +Structured Mask | 1370.4 | 772.83 |
| +Preprocessing | 569.81 | 702.44 |
| +Block-wise Opt | 14.22 | 20.78 |
| **Full PTQ1.61** | **9.67** | **13.51** |

**Salient Channel Ratio Impact:**
- 10%: Worse performance
- 20%: Optimal balance (1.61-bit)
- 30%: Best performance but 1.91-bit
- Choice: 20% for true sub 2-bit constraint

</div>

<div class="highlight">

**Key Findings:** All components essential, preprocessing provides largest single improvement

</div>

---

## Results: Generalization to Other Methods

<div class="highlight-box">

**Available Visualization:** `bar_chart.pdf` showing preprocessing impact on baselines

</div>

<div class="compact">

**Quantization Preprocessing Effectiveness:**

| Method | Original | +Preprocessing | Improvement |
|--------|----------|----------------|-------------|
| **2-bit GPTQ** | Complete Collapse | Functional | Recovery |
| **OmniQuant** | Baseline | Significant boost | +15-20% |
| **BiLLM** | Baseline | Notable improvement | +10-15% |
| **PB-LLM** | Baseline | Substantial gains | +20-25% |

**Cross-Architecture Success:**
- Effective on both LLaMA and OPT families
- Scalable across different model sizes
- Universal applicability to various PTQ methods

</div>

<div class="highlight-box">

**Innovation Impact:** Preprocessing paradigm beneficial for all extremely low-bit PTQ methods

</div>

---

## Technical Contributions

<div class="compact">

**1. First True Sub 2-bit PTQ Method**
- Real 1.61-bit effective quantization (not 2.7 or 2.1 bits)
- Structured mask with negligible 0.0002-bit overhead
- Mathematically rigorous error bound analysis

**2. Novel Block-wise Optimization Framework**
- Joint consideration of magnitude gaps and angular biases
- Row-wise dependency modeling in scaling factor learning
- Superior to analytical derivation approaches

**3. Quantization Preprocessing Paradigm**
- Transform model distribution before quantization
- Restorative LoRA for weight pattern optimization
- Generalizable to other extremely low-bit methods

**4. Comprehensive Theoretical Foundation**
- Mathematical derivation of quantization error upper bounds
- Input activation impact analysis
- Structured vs unstructured mask comparison

</div>

---

## Comparison with Related Work

<div class="two-columns">

**vs PB-LLM:**
- True 1.61-bit vs 2.7-bit actual
- Structured vs unstructured mask
- 64% better performance on LLaMA-7B
- Block-wise vs analytical optimization

**vs BiLLM:**
- 1.61-bit vs 2.1-bit actual
- Preprocessing paradigm addition
- Consistent improvements across models
- Angular bias consideration

</div>

<div class="two-columns">

**vs High-bit PTQ (OmniQuant, GPTQ):**
- Lower bit-width with better performance
- Extreme quantization capability
- Memory efficiency advantages
- Novel preprocessing approach

**vs AWQ/OWQ:**
- Different mathematical motivation
- Structured vs Hessian-based masking
- Extreme low-bit specialization
- No approximation errors

</div>

---

## Bit-width Analysis: Memory Efficiency

<div class="formula">

**Average Bit-width Calculation:**
$$b = 1 \times r_b + b_{salient} \times (1-r_b) + b_{index} + b_{additional}$$

**PTQ1.61 Breakdown:**
- Weight bits: $0.8 \times 1 + 0.2 \times 4 = 1.6$
- Index bits: $0.0002$ (structured mask)
- Additional bits: $0.008$ (scaling factors)
- **Total: 1.61 bits per weight**

**Comparison:**
- PB-LLM: $0.9 \times 1 + 0.1 \times 8 + 1.0 = 2.7$ bits
- BiLLM: $1.0 + 0.1 + 1.0 = 2.1$ bits
- **PTQ1.61: 1.61 bits (truly sub 2-bit!)**

</div>

<div class="highlight">

**Memory Advantage:** 40% reduction compared to BiLLM, 68% compared to PB-LLM

</div>

---

## Limitations and Future Work

<div class="compact">

**Current Limitations:**
- Preprocessing requires additional training time (~2 hours for LLaMA-7B)
- Commercial GPU hardware lacks native support for 1.61-bit operations
- Evaluation limited to simulation-based quantization
- Calibration dataset dependency for optimization

**Future Directions:**
- Hardware-specific kernel optimization for deployment
- Extension to even lower bit-widths (1-bit, sub 1-bit)
- Integration with activation quantization
- Automated hyperparameter optimization

**Hardware Considerations:**
- Current evaluation uses fake quantization
- Real-world deployment pending hardware support
- Kernel design simpler due to INT format consistency
- Expected commercial support following GPU development trends

**Research Impact:**
- Opens new paradigm of quantization preprocessing
- Establishes mathematical foundation for extreme quantization
- Provides blueprint for future extremely low-bit methods

</div>

---

## Conclusion

<div class="highlight">

**PTQ1.61 achieves the first truly sub 2-bit post-training quantization for LLMs with outstanding performance**

</div>

<div class="compact">

**Key Achievements:**
✅ First true sub 2-bit PTQ method (1.61-bit effective)
✅ One-dimensional structured mask with 0.0002-bit overhead
✅ Novel block-wise optimization considering row dependencies and angular biases
✅ Quantization preprocessing paradigm transforming weight distributions
✅ Superior performance across LLaMA and OPT families
✅ Generalizable preprocessing benefits for all extremely low-bit PTQ methods

**Performance Highlights:**
- 64% better than BiLLM on LLaMA-7B
- Outperforms 2-bit methods while using only 1.61 bits
- Consistent improvements across reasoning benchmarks
- Universal applicability demonstrated on multiple architectures

**Research Impact:**
- Establishes new paradigm for extremely low-bit quantization
- Provides mathematical foundation for error bound optimization
- Opens preprocessing-based approach for future quantization research

</div>

---

## Q&A

<div class="highlight">

**Thank you for your attention!**

Questions and Discussion

</div>

<div class="compact">

**Contact Information:**
- Paper: "PTQ1.61: Push the Real Limit of Extremely Low-Bit Post-Training Quantization Methods for Large Language Models"
- Code: https://github.com/zjq0455/PTQ1.61
- Email: jiaqizhao0455@outlook.com
- Institutions: Harbin Institute of Technology (Shenzhen) & Illinois Institute of Technology

**Key Takeaways:**
- True sub 2-bit quantization requires addressing mask overhead
- Input activation patterns provide structured guidance for weight preservation
- Quantization preprocessing can transform models for better quantization amenability
- Block-wise optimization crucial for extremely low-bit scenarios
- Mathematical rigor essential for extreme quantization limits

</div> 