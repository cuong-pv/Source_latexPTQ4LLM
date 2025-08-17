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

# BiLLM: Achieving Binary Weight and Activation for LLMs using Post-Training Quantization

<div class="author">

**Authors:** Siqing Song, Chuang Wang, Ruiqi Wang, Yi Yang, Xuyao Zhang

**Affiliations:** 
- MAIS, Institute of Automation, Chinese Academy of Sciences
- School of AI, University of Chinese Academy of Sciences  
- Huawei Technologies Ltd.

</div>

---

## Problem Statement

<div class="highlight-box">

**Challenge:** Existing LLM quantization methods suffer from severe performance degradation when using weights and activations below 4 bits (W4A4)

</div>

<div class="two-columns">

**Current Limitations:**
- RTN (Round-to-Nearest) quantization insufficient for very low-bit quantization
- Vector quantization methods cannot accelerate inference (require dequantization)
- Existing methods struggle with W2A4 and fail at W1A1

**Our Goal:**
- Achieve W(1+1)A(1×4) quantization
- Enable pure binary operations in inner loops
- Maintain reasonable model performance
- Significant memory reduction and speed improvement

</div>

---

## Overview: BiLLM Framework

<div class="highlight">

**Key Innovation:** W(1+1)A(1×4) Post-Training Quantization Framework

</div>

<div class="compact">

**Weight Quantization: W(1+1)**
- 1 bit for binary weight values
- +1 bit for fine-grained grouping
- EM-based optimization with Hessian weighting

**Activation Quantization: A(1×4)**
- Decompose INT4 activations into 4×INT1 format
- Smooth scaling factors to reduce quantization errors
- Enable pure boolean operations

**Mixed Precision:**
- 3% outlier channels in INT8 for critical values
- 97% normal channels in binary format

</div>

---

## Architecture: BWA (Binarized Weight and Activation) Attention

<div class="formula">

**Core Transformation:**
```
FP16 Input → RMSNorm → INT4 → 4×INT1 → BWA FC Layer → Output
```

</div>

**Key Components:**

1. **Two-Level Grouping Strategy**
   - Channel-wise grouping (32 groups of 128 channels each)
   - Element-wise grouping within each channel group

2. **Boolean Inner-Loop Computation**
   - Matrix-vector multiplication uses only binary operations
   - Significant computational speedup

3. **Mixed Precision Handling**
   - Outliers in INT8, normal values in INT1

---

## Method 1: Fine-Grained Group Hessian-Aware Quantization

<div class="formula">

**Objective Function:**
$$\mathcal{L}_{\hat{\boldsymbol{W}}} = \Big\Vert \frac{1}{\text{diag}(\boldsymbol{H}^{-1})} (\boldsymbol{W}-\hat{\boldsymbol{W}}) \Big\Vert_{2}^2$$

**Weight Parameterization:**
$$\boldsymbol{W}_{j,(B\ell +i)} \approx \hat{\boldsymbol{W}}_{j,(B\ell +i)} = \alpha_{j,\ell,s} q_{j,(B\ell +i)} + \beta_{j,\ell,s}$$

</div>

<div class="compact">

**EM-Based Optimization:**
- **E-step:** Classify weights into nearest clusters using Hessian-weighted distances
- **M-step:** Update cluster centroids to minimize weighted quantization error
- **Block Compensation:** GPTQ-style error compensation between steps

</div>

---

## Method 2: Binarized Residual Decomposition

<div class="formula">

**Activation Decomposition:**
$$\boldsymbol{x}_i \approx \hat{\boldsymbol{x}}_i = \sum_{a=-1}^3\mu_{a} b_{i,a}$$

**Scaling Factor Balancing:**
$$\mu_i = \mu_i + \text{Avg}\left(\frac{\mu_i\textbf{B}_i}{\mu\textbf{X}_{\text{INT4}}}\odot\mathbb{E}\right)$$

</div>

<div class="two-columns">

**Benefits:**
- Transform INT4 → 4×INT1 equivalently
- Independent scaling factor optimization
- Smooth error distribution across channels

**Implementation:**
- Minimize L1 quantization error
- Preserve original quantization distribution
- Enable efficient bit-wise operations

</div>

---

## Boolean Operations: Efficient Implementation

<div class="formula">

**Binarized FC Layer Computation:**
$$y_j = \sum_{\ell=0}^{ \lceil C_{\text{in}}/B \rceil -1 } \sum_{a=-1}^{3} \mu_{\ell,a} \sum_{s=0,1} \Big[ \alpha_{j,\ell,s} v_{j,\ell,s,a} + \beta_{j,\ell,s} r_{j,\ell,s,a} \Big]$$

**Bit-wise Operations:**
$$v_{j,\ell,s=0,a} = \text{Popc}( e_{j,\ell,a} \land m_{j,\ell} )$$
$$v_{j,\ell,s=1,a} = \text{Popc}( e_{j,\ell,a} \land ( \lnot m_{j,\ell} ) )$$

</div>

<div class="highlight">

**Key Advantage:** Inner loop reduces from 4096 float operations to four 128-bit boolean operations with ~10x speedup

</div>

---

## Experimental Setup

<div class="compact">

**Models Evaluated:**
- LLaMA-7B, LLaMA-13B, LLaMA2-7B, LLaMA2-13B
- Vicuna-v1.5-7B

**Benchmarks:**
- **Perplexity:** WikiText-2, PTB, C4 datasets
- **Zero-shot QA:** PIQA, ARC-E, ARC-C, BoolQ, HellaSwag, WinoGrande

**Baselines:**
- GPTQ, QuaRot, Atom (W4A4 and W2A4 configurations)
- Vector quantization methods (VPTQ, GPTVQ)

**Hardware:**
- NVIDIA A6000 GPU for efficiency evaluation
- Comparison with CUTLASS INT4/INT8 kernels

</div>

---

## Results: Perplexity Performance

<div class="highlight-box">

**Outstanding W(1+1)A(1×4) Results vs W2A4 Baselines:**

</div>

<div class="compact">

| Model | Method | WikiText-2↓ | PTB↓ | C4↓ |
|-------|--------|-------------|------|-----|
| **LLaMA-7B** | FP16 | 5.68 | 27.34 | 7.08 |
| | QuaRot W2A4 | 19.52 | 389.12 | 35.48 |
| | Atom W2A4 | 11.62 | 158.13 | 20.16 |
| | **Ours W(1+1)A(1×4)** | **8.58** | **76.09** | **12.27** |
| **LLaMA2-7B** | FP16 | 5.47 | 22.51 | 6.97 |
| | **Ours W(1+1)A(1×4)** | **8.89** | **69.46** | **12.74** |

</div>

<div class="highlight">

**Key Achievement:** Significant performance improvement over existing W2A4 methods while using lower bit-width

</div>

---

## Results: Zero-shot QA Accuracy

<div class="compact">

| Model | Method | PIQA | ARC-E | ARC-C | BoolQ | HellaSwag | WinoGrande | **Avg** |
|-------|--------|------|-------|-------|-------|-----------|------------|---------|
| **LLaMA-7B** | FP16 | 77.37 | 52.48 | 41.38 | 73.06 | 72.99 | 67.01 | 64.05 |
| | QuaRot W2A4 | 60.71 | 33.12 | 25.68 | 62.08 | 37.43 | 52.25 | 45.21 |
| | Atom W2A4 | 56.88 | 32.49 | 26.11 | 57.83 | 40.04 | 51.93 | 44.21 |
| | **Ours W(1+1)A(1×4)** | **68.88** | **45.03** | **30.89** | **69.63** | **55.41** | **59.35** | **54.87** |

</div>

<div class="highlight">

**Performance Gap Recovery:** Our method recovers substantial performance compared to extreme quantization baselines

</div>

---

## Results: Model Compression and Efficiency

<div class="two-columns">

**Model Size Reduction:**
| Model | FP16 | Ours | Compression |
|-------|------|------|-------------|
| LLaMA-7B | 13.5GB | 2.69GB | **5.0×** |
| LLaMA-13B | 24.2GB | 4.82GB | **5.0×** |
| LLaMA-65B | 121.0GB | 24.11GB | **5.0×** |

**Quantization Time:**
- LLaMA-7B: ~20 minutes
- LLaMA-13B: ~30 minutes

</div>

<div class="highlight">

**Computational Efficiency:** W(1+1)A(1×4) kernel achieves significant speedup over INT4/INT8 implementations across different matrix sizes

</div>

---

## Ablation Studies

<div class="compact">

**Outlier Channel Analysis:**

| Outlier Channels | WikiText-2↓ | PTB↓ | C4↓ | Avg Accuracy↑ |
|------------------|-------------|------|-----|----------------|
| 0 | 471.19 | 1025.28 | 228.17 | 39.38 |
| 128 (3%) | **8.58** | **76.09** | **12.27** | **54.87** |
| 256 (6%) | 8.20 | 65.97 | 11.70 | 54.59 |
| 512 (12%) | 7.80 | 57.44 | 10.90 | 56.11 |

</div>

<div class="highlight-box">

**Key Finding:** Using only 3% outlier channels in INT8 provides excellent performance-efficiency trade-off

</div>

---

## Technical Contributions

<div class="compact">

**1. Novel Quantization Framework**
- First W(1+1)A(1×4) post-training quantization for LLMs
- Enables pure boolean operations in inner loops

**2. EM-based Weight Binarization**
- Hessian-aware fine-grained grouping
- Superior to RTN quantization methods
- Block-wise error compensation

**3. Binarized Residual Decomposition**
- INT4 → 4×INT1 transformation with scaling factor balancing
- Minimizes quantization errors while enabling bit operations

**4. Hardware-Friendly Implementation**
- Efficient bit-wise operations (XOR, AND, POPC)
- Minimal outlier overhead (3% channels)
- Significant speedup over existing methods

</div>

---

## Comparison with Related Work

<div class="two-columns">

**vs RTN Quantization:**
- RTN: Equally spaced quantized values
- Ours: Optimally placed values via EM
- Better performance at ultra-low bits

**vs Vector Quantization:**
- VQ: Requires dequantization, no speedup
- Ours: Pure binary operations, fast inference
- Hardware-friendly implementation

</div>

<div class="two-columns">

**vs QAT Methods (BitNet, OneBit):**
- QAT: Requires expensive retraining
- Ours: Post-training quantization only
- Practical for large models

**vs Other PTQ (BiLLM, STBLLM):**
- Previous: Weight-only binarization
- Ours: Both weight and activation binarization
- Complete acceleration pipeline

</div>

---

## Limitations and Future Work

<div class="compact">

**Current Limitations:**
- Performance gap still exists compared to FP16 models
- Limited to specific model architectures (LLaMA-like)
- Requires careful hyperparameter tuning for different models

**Future Directions:**
- Extension to other LLM architectures (GPT, T5, etc.)
- Integration with other acceleration techniques
- Further optimization of boolean operation kernels
- Adaptive outlier selection strategies

**Hardware Implementation:**
- Custom ASIC designs for boolean operations
- Memory bandwidth optimization
- Energy efficiency improvements

</div>

---

## Conclusion

<div class="highlight">

**BiLLM achieves breakthrough in ultra-low-bit LLM quantization through W(1+1)A(1×4) framework**

</div>

<div class="compact">

**Key Achievements:**
✅ First successful W(1+1)A(1×4) post-training quantization for LLMs
✅ EM-based Hessian-aware weight binarization with fine-grained grouping  
✅ Binarized residual decomposition for activation quantization
✅ Pure boolean operations in inner loops with significant speedup
✅ 5× model compression with reasonable performance retention
✅ Superior results compared to existing W2A4 methods

**Impact:**
- Pushes the boundary of LLM quantization toward fully binarized models
- Enables deployment of large models on resource-constrained devices
- Provides practical framework for ultra-low-bit quantization

</div>

---

## Q&A

<div class="highlight">

**Thank you for your attention!**

Questions and Discussion

</div>

<div class="compact">

**Contact Information:**
- Paper: "Achieving binary weight and activation for LLMs using Post-Training Quantization"
- Code: https://github.com/JimmyCrave/LLM-PTQ-binarization
- Correspondence: chuang.wang@nlpr.ia.ac.cn

**Key Takeaways:**
- W(1+1)A(1×4) quantization is achievable for LLMs
- Boolean operations can significantly accelerate inference
- Fine-grained grouping and Hessian awareness are crucial
- Post-training quantization can compete with QAT methods

</div> 