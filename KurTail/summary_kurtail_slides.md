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
    font-size: 0.8em;
    line-height: 1.1;
  }
  h1 { color: #1976d2; }
  h2 { color: #388e3c; }
  h3 { color: #f57c00; }
  .author { font-size: 0.9em; color: #666; }
  .highlight-box { background: #f0f8ff; padding: 15px; border-radius: 8px; margin: 10px 0; }
---

# KurTail: Kurtosis-based LLM Quantization

<div class="author">

**Authors:** Mohammad Sadegh Akhondzadeh, Aleksandar Bojchevski, Evangelos Eleftheriou, Martino Dazzi

**Affiliations:** 
- University of Cologne
- Axelera AI

**Contact:** akhondzadeh@cs.uni-koeln.de

</div>

---

## Problem Statement

<div class="highlight-box">

**Challenge:** LLM quantization suffers from outliers in activations, making uniform quantization schemes ineffective at extreme bit-widths (4-bit)

</div>

<div class="compact">

**Current Issues:**
- Large outliers destroy dynamic range
- Channel-wise quantization lacks hardware support
- Mixed-precision approaches complicate deployment
- Existing rotation methods suboptimal or computationally expensive

**Computational Bottlenecks:**
- **Prefilling stage:** compute-bound (benefits from W+A quantization)
- **Generation stage:** memory-bound (benefits from KV-cache quantization)
- SpinQuant requires 4× H100 GPUs for LLaMA3-70B

</div>

<div class="highlight">

**Our Goal:** Efficient learnable rotation to mitigate outliers while reducing training cost to single GPU

</div>

---

## Overview: KurTail Framework

<div class="highlight">

**Key Innovation:** Kurtosis-based rotation optimization for outlier mitigation in 4-bit quantization

</div>

<div class="compact">

**Core Approach:**
- **Kurtosis optimization:** Minimize tail density of activations
- **Layer-wise training:** Memory-efficient alternative to end-to-end optimization
- **Orthogonal constraint:** Use Cayley Adam optimizer for manifold optimization

**Target Quantization:** 4-bit Weight/Activation/KV-cache with uniform quantizers

**Computational Efficiency:**
- LLaMA3-70B: 1 GPU (vs SpinQuant's 4 GPUs)
- Training time: ~1 hour vs SpinQuant's 2+ hours
- Layer-wise inference with weight offloading

</div>

---

## Theoretical Foundation: Quantization Sensitivity

<div class="formula">

**Quantization Sensitivity Definition:**
$$\Gamma(\mathbf{x}, \epsilon) = \left| \text{MSE}(\mathbf{x}, s) - \text{MSE}(\mathbf{x}, \tilde{s}) \right|$$

**Key Theorem (Uniform vs Normal):**
For uniform $\mathbf{x}_U$ and normal $\mathbf{x}_N$ distributions:
$$\Gamma(\mathbf{x}_U, \varepsilon) < \Gamma(\mathbf{x}_N, \varepsilon) \quad \forall \varepsilon > 0$$

**Kurtosis Definition:**
$$\kappa = \frac{\mathbb{E}[(x - \mu)^4]}{(\mathbb{E}[(x - \mu)^2])^2} = \frac{\mu_4}{\sigma^4}$$

</div>

<div class="compact">

**Key Insight:** Uniform distribution is more robust to quantization step size perturbations → target uniform-like distributions through kurtosis minimization

</div>

---

## Method 1: Kurtosis Loss Function

<div class="formula">

**Kurtosis Loss:**
$$\mathcal{L}_{\kappa} = \frac{1}{L} \sum_{i=1}^{L}|\kappa(\bigoplus_{j=1}^N\mathbf{a}_i) - \kappa_u|$$

**Where:**
- $\bigoplus$ denotes concatenation of activations across all tokens
- $\kappa_u$ is the kurtosis of uniform distribution
- $L$ is the number of layers

</div>

---
## Method 1: Kurtosis Loss Function
<div class="compact">

**Motivation:**
- High kurtosis → heavy tails → outliers
- Uniform distribution has minimal kurtosis
- Minimizing kurtosis reduces outliers
- Encourages uniform-like distributions

**Implementation:**
- Store activations via layer-wise inference
- Optimize small network (Linear + RMSNorm)
- 100 iterations on 500 WikiText samples
- Cayley Adam for orthogonal constraints

</div>

---

## Method 2: Rotation Placement Strategy

<div class="highlight-box">

**Available Visualization:** `placement.tex` showing rotation placement in transformer layers

</div>

<div class="compact">

**Two Types of Rotations:**

1. **Fusible Rotations (R₁, R₂):**
   - No additional inference cost (fused with existing parameters)
   - R₁: Applied to token embeddings, fused with weights
   - R₂: Applied to value projections, varies across layers

2. **Online Rotations (R₃, R₄, R₅):**
   - Minimal computational overhead using Hadamard matrices
   - R₃: After rotational positional encoding (nullified in attention)
   - R₄: After softmax scores to values
   - R₅: In FFN blocks

**Computational Invariance:** Maintains model equivalence while transforming activation distributions

</div>

---

## Empirical Validation: Sensitivity Analysis

<div class="highlight-box">

**Available Visualizations:** `sensitivity.pgf`, `sensitivity_half.pgf`, `sensetivity.png`

</div>

<div class="two-columns">

**Quantization Sensitivity Results:**
- Random Hadamard: Reduces sensitivity
- **KurTail:** Even greater sensitivity reduction
- Strongest effect in first layer
- Pattern consistent across deeper layers

---

## Empirical Validation: Sensitivity Analysis

<div class="compact">

**Outlier Mitigation Success Rate:**
| Comparison | MHSA | FFN |
|------------|------|-----|
| KurTail vs Vanilla | 99.74% | 99.96% |
| QuaRot vs Vanilla | 99.43% | 99.96% |
| **KurTail vs QuaRot** | **63.29%** | **62.99%** |

</div>

<div class="highlight">

**Key Finding:** KurTail consistently produces smaller maximum values, enabling more efficient per-token quantization

</div>

---

## Algorithm: Layer-wise Optimization

<div class="compact">

**Training Pipeline:**

1. **Activation Collection:**
   - Run vanilla model with layer-wise inference
   - Store inputs from MHSA and FFN blocks
   - Use weight offloading to reduce GPU memory

2. **Rotation Optimization:**
   - Create small network: Linear layer + RMSNorm
   - Shuffle data from all layers and blocks
   - Optimize with kurtosis loss using Cayley Adam
   - 100 iterations on 500 WikiText samples

3. **Rotation Integration:**
   - Fuse learned rotations into original network
   - Apply computational invariance transformations
   - Different optimization for R₂ (without RMSNorm)

</div>

---

## Experimental Setup

<div class="compact">

**Models Evaluated:**
- LLaMA-2 (7B, 13B, 70B), LLaMA-3 (8B, 70B), LLaMA-3.2 (1B, 3B)
- Phi-3-mini-4k, Mixtral-8x7B

**Quantization Settings:**
- **Target:** 4-bit Weight/Activation/KV-cache
- **Weights:** GPTQ and Round-to-Nearest (RTN)
- **Activations:** Per-token dynamic symmetric, 0.98 quantile clipping
- **KV-cache:** Asymmetric quantization

**Evaluation Metrics:**
- **Perplexity:** WikiText-2 test set
- **Zero-shot reasoning:** 8 tasks (BoolQ, HellaSwag, OBQA, PIQA, SIQA, WinoGrande, ARC-E/C)
- **Complex tasks:** MMLU, MathQA

**Baselines:** QuaRot, SpinQuant, RTN baseline

</div>

---

## Results: Main Performance Comparison

<div class="highlight-box">

**Outstanding Performance Across All Models (4-bit W/A/KV):**

</div>

<div class="compact">

| Model | Method | Wiki PPL↓ | 0-shot↑ | MMLU↑ |
|-------|--------|-----------|---------|--------|
| **LLaMA-2-7B** | QuaRot | 9.01 | 60.6 | 32.7 |
| | SpinQuant | 8.97 | 61.0 | 34.8 |
| | **KurTail** | **8.54** | **61.3** | **32.9** |
| **LLaMA-3-8B** | QuaRot | 8.74 | 60.1 | 47.4 |
| | SpinQuant | 8.42 | 63.8 | 56.2 |
| | **KurTail** | **8.05** | **64.6** | **57.3** |
| **LLaMA-3-70B** | QuaRot | 4.52 | 65.1 | 62.9 |
| | SpinQuant | 4.47 | 65.7 | 59.4 |
| | **KurTail** | **4.21** | **70.7** | **73.1** |

</div>

<div class="highlight">

**Key Achievements:** 13.3% MMLU boost and 15.5% perplexity drop vs QuaRot; 2.6% MMLU gain and 2.9% perplexity reduction vs SpinQuant

</div>

---

## Results: Detailed MMLU Performance

<div class="compact">

**MMLU Performance by Domain (4-bit quantization):**

| Model | Method | Humanities | Other | STEM | Social Science | Average |
|-------|--------|------------|-------|------|----------------|---------|
| **LLaMA-2-13B** | QuaRot | 42.7 | 52.3 | 38.2 | 54.1 | 46.8 |
| | SpinQuant | 43.5 | 53.1 | 39.1 | 55.4 | 47.8 |
| | **KurTail** | **45.3** | **54.0** | **40.4** | **56.6** | **49.1** |
| **LLaMA-3-70B** | QuaRot | 55.3 | 68.5 | 53.7 | 74.1 | 62.9 |
| | SpinQuant | 50.7 | 67.0 | 51.9 | 68.1 | 59.4 |
| | **KurTail** | **65.2** | **79.1** | **63.9** | **84.2** | **73.1** |

</div>

<div class="highlight-box">

**Cross-domain Excellence:** Consistent improvements across all MMLU domains, particularly strong in LLaMA-3-70B

</div>

---

## Results: Mixture of Experts

<div class="two-columns">

**Mixtral-8x7B (RTN weights):**
| Method | Wiki PPL↓ | 0-shot↑ | MMLU↑ |
|--------|-----------|---------|--------|
| 16-bit | 3.8 | 71.2 | 68.8 |
| RTN | 909.0 | 35.4 | 23.0 |
| QuaRot | 8.7 | 55.7 | 36.8 |
| **KurTail** | **6.5** | **59.4** | **44.8** |

**Mathematical Reasoning (MathQA):**
| Model | 16-bit | QuaRot | **KurTail** |
|-------|--------|--------|-------------|
| LLaMA-2-7B | 28.24 | 26.70 | **26.77** |
| LLaMA-2-70B | 38.39 | 33.97 | **35.68** |
| LLaMA-3-8B | 42.57 | 34.30 | **36.84** |

</div>

<div class="highlight">

**Generalization:** Effective across different architectures (MoE) and reasoning tasks

</div>

---

## Computational Efficiency Analysis

<div class="two-columns">

**Training Cost Comparison:**
| Model | Method | GPUs | Time | Memory |
|-------|--------|------|------|--------|
| LLaMA-3-70B | SpinQuant | 4×H100 | 2+ hours | High |
| LLaMA-3-70B | **KurTail** | **1×H100** | **1 hour** | **Low** |

**Memory Efficiency Strategy:**
- Layer-wise inference with weight offloading
- Store activations instead of full model
- Avoid end-to-end gradient computation
- Small network optimization (Linear + RMSNorm)

</div>

<div class="highlight-box">

**Practical Impact:** Makes rotation learning accessible on consumer GPUs while achieving better performance

</div>

---

## Ablation Studies & Analysis

<div class="compact">

**Calibration Dataset Impact:**
- 512 samples for most models
- 256 samples for Mixtral and LLaMA-70B (more layers)
- WikiText training set, sequence length 2048

**Optimizer Choice:**
- Cayley Adam for orthogonal manifold optimization
- Essential for maintaining computational invariance
- Standard optimizers fail orthogonality constraints

**Quantile Clipping:**
- 0.98 quantile for activation clipping
- Balances outlier mitigation with information preservation
- Consistent across all experiments

**Layer-wise vs End-to-end:**
- Layer-wise enables memory efficiency
- Avoids need for full model gradient computation
- Maintains rotation quality while reducing costs

</div>

---

## Technical Contributions

<div class="compact">

**1. Kurtosis-based Rotation Learning**
- Novel use of kurtosis to minimize tail density
- Theoretically grounded in quantization sensitivity
- More effective than random rotations

**2. Memory-efficient Training**
- Layer-wise optimization eliminates need for full model loading
- Weight offloading enables single GPU training
- Significant cost reduction vs end-to-end methods

**3. Comprehensive Quantization Framework**
- Simultaneous Weight/Activation/KV-cache quantization
- Strategic rotation placement (fusible + online)
- Hardware-friendly uniform quantizers only

**4. Strong Empirical Results**
- Consistent improvements across model families
- Generalizes to MoE architectures
- Effective on both perplexity and reasoning tasks

</div>

---

## Comparison with Related Work

<div class="compact">

**vs QuaRot:**
- Random vs learnable rotations
- 13.3% MMLU improvement
- 15.5% perplexity reduction
- Similar computational framework

**vs SpinQuant:**
- End-to-end vs layer-wise optimization
- 2.6% MMLU improvement
- 2.9% perplexity reduction
- 4× reduction in GPU requirements

</div>

---

## Comparison with Related Work

<div class="compact">

**vs Mixed-precision Methods:**
- Uniform quantizers vs specialized hardware
- Simpler deployment pipeline
- Better performance on reasoning tasks

**vs Weight-only Quantization:**
- Addresses activation outliers directly
- Enables full W/A/KV quantization
- Greater memory and compute savings

</div>

---

## Limitations and Future Work

<div class="compact">

**Current Limitations:**
- Still requires calibration dataset for optimization
- Layer-wise approach may miss global dependencies
- Limited to 4-bit quantization evaluation
- Computational overhead from online rotations

**Future Directions:**
- Extension to 3-bit and 2-bit quantization
- Hardware-specific kernel optimization
- Integration with other compression techniques
- Automated hyperparameter tuning

**Theoretical Extensions:**
- Analysis of other statistical moments beyond kurtosis
- Connection to optimal transport theory
- Generalization bounds for rotation learning

**Practical Applications:**
- Edge device deployment optimization
- Real-time inference acceleration
- Integration with model pruning and distillation

</div>

---

## Conclusion

<div class="highlight">

**KurTail achieves superior LLM quantization through kurtosis-based rotation learning with unprecedented efficiency**

</div>

<div class="compact">

**Key Achievements:**
✅ Kurtosis-based rotation learning for outlier mitigation
✅ Layer-wise optimization reducing training cost from 4 GPUs to 1 GPU
✅ 13.3% MMLU improvement and 15.5% perplexity reduction vs QuaRot
✅ Consistent gains over SpinQuant with 4× less computational cost
✅ Successful 4-bit W/A/KV quantization across model families
✅ Generalization to Mixture of Experts architectures

**Impact:**
- Makes rotation learning accessible on consumer hardware
- Provides theoretical foundation linking kurtosis to quantization robustness
- Enables practical deployment of large models with extreme quantization
- Opens new research directions in statistical moment optimization

</div>

---

## Q&A

<div class="highlight">

**Thank you for your attention!**

Questions and Discussion

</div>

<div class="compact">

**Contact Information:**
- Paper: "KurTail: Kurtosis-based LLM Quantization"
- Correspondence: akhondzadeh@cs.uni-koeln.de
- Affiliations: University of Cologne & Axelera AI

**Key Takeaways:**
- Kurtosis optimization effectively reduces activation outliers
- Layer-wise training dramatically reduces computational requirements
- Uniform distributions are optimal for uniform quantization
- Memory-efficient approaches can outperform end-to-end methods
- Statistical moments provide valuable guidance for quantization

</div> 