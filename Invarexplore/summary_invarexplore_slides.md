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
    font-size: 0.85em;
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
  .compact-small {
    font-size: 0.65em;
    line-height: 1.;
  }
  h1 { color: #1976d2; }
  h2 { color: #388e3c; }
  h3 { color: #f57c00; }
  .author { font-size: 0.9em; color: #666; }
  .highlight-box { background: #f0f8ff; padding: 15px; border-radius: 8px; margin: 10px 0; }
---

# InvarExplore: Exploring Model Invariance with Discrete Search for Ultra-Low-Bit Quantization

<div class="author">

**Authors:** Yuqiao Wen, Yanshuai Cao, Lili Mou

**Affiliations:** 
- University of Alberta & Alberta Machine Intelligence Institute (Amii)
- RBC Borealis
- Canada CIFAR AI Chair

**Contact:** yq.when@gmail.com, yanshuai.cao@borealisai.com, doublepower.mou@gmail.com

</div>

---

## Problem Statement

<div class="highlight-box">

**Challenge:** Ultra-low-bit quantization (2-3 bits) causes severe performance degradation due to outlier sensitivity and limited exploration of model invariance

</div>

<div class="compact-small">

**Current Limitations:**
- **Outlier Sensitivity:** Quantization parameters depend heavily on min/max weights
- **Limited Invariance Exploration:** Previous methods focus on scaling only
- **Gradient-based Constraints:** Require straight-through estimation and special treatments
- **Permutation Blind Spot:** Non-differentiable transformations unexplored

**Existing Approaches:**
- AWQ: Manual heuristics for weight scaling
- OmniQuant: Gradient-based scaling optimization  
- SpinQuant: Orthogonal transformations with Cayley SGD
- Missing: Systematic exploration of different invariances



<div class="highlight">

**Our Goal:** Unified framework to systematically explore permutation, scaling, and rotation invariance for ultra-low-bit quantization

</div>
</div>

---

## Overview: InvarExplore Framework

<div class="highlight">

**Key Innovation:** First framework to systematically explore multiple model invariances with discrete search for ultra-low-bit quantization

</div>

<div class="compact">

**Core Components:**
1. **Unified Invariance Framework:** Explore permutation, scaling, and rotation transformations
2. **Discrete Search Algorithm:** Activation-guided hill-climbing for non-differentiable optimizations
3. **Synergistic Combination:** Joint exploration of multiple invariance types

**Key Advantages:**
- Compatible with existing quantization methods (GPTQ, AWQ, OmniQuant)
- Handles non-differentiable permutation invariance
- Lightweight: only requires forward passes on small calibration sets
- Add-on improvement over state-of-the-art methods

**Target Setting:** 2-bit integer quantization with 85% memory savings

</div>

---

## Mathematical Foundation: Invariant Transformations

<div class="formula">

**Constrained Optimization Problem:**
$$\operatorname*{minimize}_{\boldsymbol{\theta}} \quad \mathcal L(\mathbf X, \mathcal{Q}(\boldsymbol{\theta}))$$
$$\text{subject to} \quad \mathcal M(\mathbf x; \boldsymbol{\theta}) = \mathcal M(\mathbf x; \boldsymbol{\theta}_0),\; \forall \mathbf x$$

**Feed-forward Block Structure:**
$$\mathbf z = \mathbf W_{\text{down}}f(\mathbf W_\text{up} \mathbf x + \mathbf b_{\text{up}}) + \mathbf b_{\text{down}}$$

**Quantization Function:**
$$\mathcal{Q}(\mathbf W_g) = \operatorname{round}(\mathbf W_g / s_g) + z_g$$

</div>

<div class="compact">

**Key Insight:** Invariant transformations preserve unquantized model behavior but may have different quantization performance due to non-invertible rounding

</div>

---

## Method 1: Permutation Invariance

<div class="formula">

**Permutation Matrix Property:**
$$\mathbf P^\top\mathbf P = \mathbf I \quad \text{(perfect cancellation)}$$

**Invariant Transformation:**
$$(\mathbf W_{\text{down}}\mathbf P^\top) f((\mathbf P \mathbf W_\text{up}) \mathbf x + \mathbf P \mathbf b_{\text{up}}) + \mathbf b_{\text{down}} = \mathbf z$$

**Transformed Parameters:**
$$\overline{\mathbf W}_\text{up} = \mathbf P \mathbf W_\text{up}, \quad \overline{\mathbf b}_\text{up} = \mathbf P \mathbf b_\text{up}$$
$$\overline{\mathbf W}_\text{down} = \mathbf W_\text{down} \mathbf P^\top$$

</div>

<div class="compact-small">

**Key Properties:**
- **Non-differentiable:** Cannot be optimized with gradient-based methods
- **Symmetric local minima:** Creates non-convex optimization landscape
- **Efficient implementation:** Permutation achieved by indexing, not matrix multiplication
- **Under-explored:** Previous work cannot effectively handle permutation invariance

</div>

---

## Method 2: Scaling Invariance

<div class="formula">

**Scaling Matrix:**
$$\mathbf S = \text{diag}(\mathbf s), \quad \mathbf S^{-1}\mathbf S = \mathbf I$$

**Invariant Property (for ReLU-like activations):**
$$(\mathbf W_{\text{down}}\mathbf S^{-1}) f((\mathbf S \mathbf W_\text{up}) \mathbf x + \mathbf S \mathbf b_{\text{up}}) + \mathbf b_{\text{down}} = \mathbf z$$

**Scaled Parameters:**
$$\overline{\mathbf W}_\text{up} = \mathbf S \mathbf W_\text{up}, \quad \overline{\mathbf b}_\text{up} = \mathbf S \mathbf b_\text{up}$$
$$\overline{\mathbf W}_\text{down} = \mathbf W_\text{down} \mathbf S^{-1}$$

</div>

<div class="compact-small">

**Implementation Details:**
- Only valid for certain activation functions (ReLU, LeakyReLU)
- AWQ already explores scaling heuristically
- Our framework enables systematic exploration
- Can be combined with other invariances

</div>

---

## Method 3: Rotation Invariance
<div class="compact">
<div class="formula">

**Block-Diagonal Rotation Matrix:**
$$\mathbf R = \begin{bmatrix}
\cos \phi_1 & -\sin \phi_1 & \cdots & 0 & 0 \\
\sin \phi_1 & \cos \phi_1 & \cdots & 0 & 0 \\
\vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & \cdots & \cos \phi_{d/2} & -\sin \phi_{d/2} \\
0 & 0 & \cdots & \sin \phi_{d/2} & \cos \phi_{d/2}
\end{bmatrix}$$

**Approximate Invariance:**
$$(\mathbf W_{\text{down}}\mathbf R^\top) f((\mathbf R \mathbf W_\text{up}) \mathbf x + \mathbf R \mathbf b_{\text{up}}) + \mathbf b_{\text{down}} \approx \mathbf z$$

</div>

</div>

<div class="compact">

**Key Properties:**
- **Approximate invariance:** Only exact for linear activations
- **Small rotation impact:** <0.001% difference in cross-entropy loss
- **Rotary embedding inspired:** Pairwise 2D rotations
- **Different from SpinQuant:** True rotations vs general orthogonal transformations
</div>

---

## Algorithm: Activation-Guided Discrete Search

<div class="formula">

**Search Objective:**
$$\mathcal L = \mathcal L_{\text{KL}}(\mathbf X, \mathcal{Q}(\boldsymbol{\theta})) + \alpha \cdot \text{MSE}(\mathbf H, \mathbf H_0)$$

**Where:**
- $\mathcal L_{\text{KL}}$: Cross-entropy loss on calibration set
- $\text{MSE}(\mathbf H, \mathbf H_0)$: Activation matching between original and transformed model
- $\alpha$: Balancing hyperparameter (cross-entropy 10× more important initially)

</div>

<div class="compact-small">

**Hill-Climbing Search Steps:**
1. **Sample transformations:** $\boldsymbol{\pi}' \leftarrow \text{shuffle}(\boldsymbol{\pi}_l)$, $\mathbf s' \sim \mathcal N(\mathbf s_l, \sigma_s^2)$, $\boldsymbol{\phi}' \sim \mathcal N(\boldsymbol{\phi}_l, \sigma_r^2)$
2. **Apply transformation:** $\boldsymbol{\theta}' \leftarrow \text{apply\_transformation}(\boldsymbol{\theta}, \boldsymbol{\pi}', \mathbf s', \boldsymbol{\phi}', l)$
3. **Evaluate objective:** Compute $\mathcal L'$ on quantized model
4. **Accept if better:** Update parameters if $\mathcal L' < \mathcal L_{\text{best}}$

**Hyperparameters:** $\sigma_s = 1\text{e-}2$, $\sigma_r = 1\text{e-}5$ (smaller for rotation due to high variance)

</div>

---

## Experimental Setup

<div class="compact">

**Models Evaluated:**
- **OPT Family:** 1.3B, 2.7B, 6.7B, 13B parameters
- Focus on ultra-low-bit (2-bit) quantization with group size 128

**Baseline Methods:**
- **GPTQ:** Sequential weight quantization with compensation
- **AWQ:** Heuristic scaling based on activation magnitudes  
- **OmniQuant:** Gradient-based scaling optimization

**Evaluation Datasets:**
- **Language Modeling:** WikiText-2, C4 (perplexity)
- **Reasoning Tasks:** ARC-C/E, BoolQ, HellaSwag, PIQA, WinoGrande

</div>

---
## Calibration Setup


**Calibration Setup:**
- 32 sequences from Pile corpus, 512 tokens each
- Memory efficient: much shorter than model context window (2048)
- 5-shot in-context learning for evaluation

**Implementation Details:**
- 10K optimization steps typically sufficient
- Activation matching on 10 layers (memory constraint)
- Compatible with existing quantization frameworks


---

## Results: Main Performance Comparison

<div class="highlight-box">

**Consistent Add-on Improvements Across All Methods and Model Sizes**

</div>

<div class="compact">

**WikiText-2 Perplexity (Lower Better):**

| Model | Method | 1.3B | 2.7B | 6.7B | 13B |
|-------|--------|------|------|------|-----|
| **GPTQ** | Baseline | 396.28 | 206.06 | 30.31 | 40.20 |
| | +InvarExplore | **213.33** | **103.09** | **27.83** | **29.49** |
| **AWQ** | Baseline | 53.57 | 80.24 | 26.11 | 35.89 |
| | +InvarExplore | **41.89** | **50.07** | **22.65** | **26.26** |
| **OmniQuant** | Baseline | 23.96 | 18.15 | 14.43 | 12.94 |
| | +InvarExplore | **23.33** | **17.94** | **14.20** | **12.73** |

</div>

<div class="highlight">

**Key Achievements:** 30-50% perplexity reduction for GPTQ/AWQ, consistent improvements for OmniQuant across all model sizes

</div>

---

## Results: Reasoning Performance

<div class="compact">

**Average Reasoning Accuracy Across 6 Tasks:**

| Model Size | Method | Baseline | +InvarExplore | Improvement |
|------------|--------|----------|---------------|-------------|
| **1.3B** | GPTQ | 40.93% | **42.94%** | +2.01% |
| | AWQ | 41.69% | **44.33%** | +2.64% |
| | OmniQuant | 47.12% | **47.58%** | +0.46% |
| **13B** | GPTQ | 48.57% | **51.95%** | +3.38% |
| | AWQ | 51.85% | **55.13%** | +3.28% |
| | OmniQuant | 59.55% | **59.67%** | +0.12% |

**Statistical Significance:** 58 wins, 11 losses, 3 ties (p-value = 8e-9)

</div>

<div class="highlight-box">

**Orthogonal Benefits:** InvarExplore provides add-on improvements to all existing quantization methods

</div>

---

## Results: Ablation Studies

<div class="two-columns">

**Individual Transformation Analysis:**
| Transformation | WikiText-2 | Average Reasoning |
|----------------|------------|---------------|
| AWQ Baseline | 35.89 | 51.85% |
| +Permutation | 29.95 | 53.77% |
| +Scaling | 33.19 | 52.92% |
| +Rotation | 30.21 | 54.28% |
| **+All Combined** | **26.26** | **55.13%** |

**Key Findings:**
- Permutation and rotation more effective than scaling
- AWQ already optimizes scaling, limiting gains
- Combined approach shows synergistic effects

</div>

---
## Results: Ablation Studies

<div class="two-columns">

**Bits and Group Size Analysis:**
| Setting | Baseline | +InvarExplore | Improvement |
|---------|----------|---------------|-------------|
| 1-bit, G64 | 93672.90 | **6823.46** | **Order of magnitude** |
| 2-bit, G64 | 20.26 | **19.02** | **6% perplexity** |
| 2-bit, G128 | 35.89 | **26.26** | **27% perplexity** |
| 3-bit, G128 | 10.81 | **10.77** | **Minimal (saturated)** |

**Observations:**
- Most effective in ultra-low-bit settings
- 2-bit achieves 85% memory savings with significant improvements

</div>

---

## Results: Optimization Analysis

<div class="highlight-box">

**Available Visualization:** `curve.pdf` showing optimization curves and acceptance rates

</div>

<div class="two-columns">

**Activation Matching Impact:**
| Layers Matched | Extra Memory | WikiText-2 | Avg Reasoning |
|----------------|--------------|------------|---------------|
| 0 layers | 0.00 GiB | 29.26 | 54.51% |
| 1 layer | 0.31 GiB | 27.87 | 54.76% |
| 5 layers | 1.56 GiB | 27.09 | 54.75% |
| **10 layers** | **3.13 GiB** | **26.26** | **55.13%** |

---

## Results: Optimization Analysis

<div class="compact">




**Key Insight:** More activation matching improves performance, but even without it (0 layers) significant gains achieved



**Search Efficiency:**
- **High initial acceptance:** ~80% at beginning
- **Efficient convergence:** Steadily decreasing acceptance rate
- **10K steps sufficient:** Empirical convergence achieved
- **Calibration impact:** Fewer sequences faster convergence but slower test improvement

**Memory Efficiency:**
- 512-token sequences << 2048 context window
- Quadratic attention scaling makes short sequences advantageous
- Works with single sequence for resource-constrained scenarios

</div>

---

## Technical Contributions

<div class="compact-small">

**1. Unified Invariance Exploration Framework**
- First systematic exploration of permutation, scaling, and rotation
- Theoretical foundation for model invariance in quantization
- Compatible with existing quantization methods

**2. Discrete Search Algorithm Innovation**
- Handles non-differentiable permutation transformations
- Activation-guided hill-climbing with random walk sampling
- Avoids gradient approximation issues and constraint violations

**3. Synergistic Combination Benefits**
- Joint exploration more effective than individual transformations
- Permutation and rotation complement existing scaling approaches
- Framework enables future exploration of other invariances

**4. Practical Ultra-low-bit Quantization**
- Significant improvements in challenging 2-bit setting
- Lightweight approach requiring only forward passes
- Order of magnitude improvements for 1-bit quantization

</div>

---

## Comparison with Related Work

<div class="two-columns compact">

<div>

**vs AWQ:**
- Systematic vs heuristic scaling exploration
- Adds permutation and rotation invariance
- 27% perplexity improvement on 2-bit 13B OPT
- Compatible add-on approach

**vs OmniQuant:**
- Discrete search vs gradient-based optimization
- No straight-through estimation required
- Modest but consistent improvements
- Handles non-differentiable transformations

</div>

<div>

**vs SpinQuant:**
- True rotations vs general orthogonal transformations
- Discrete search vs Cayley SGD constraints
- Systematic permutation exploration
- Focus on ultra-low-bit setting

**vs Sequential Methods (GPTQ):**
- Layer-wise vs sequential optimization
- 30-50% perplexity improvements
- Considers inter-layer dependencies
- Activation matching guidance

</div>

</div>

---

## Algorithm Details: Implementation

<div class="compact">

**Search Algorithm Pseudocode:**
```
**Algorithm Outline:**

1. **Initialization:**  
   For each layer $l$, initialize:
   - Permutation: $\boldsymbol{\pi}_l$
   - Scaling: $\mathbf{s}_l$
   - Rotation: $\boldsymbol{\phi}_l$

2. **Iterative Optimization:**  
   For each optimization step:
   - **Propose Candidate Transformations:**
     - $\boldsymbol{\pi}_l' \leftarrow$ randomly shuffle $\boldsymbol{\pi}_l$
     - $\mathbf{s}_l' \leftarrow$ sample from $\mathcal{N}(\mathbf{s}_l, \sigma_s^2)$
     - $\boldsymbol{\phi}_l' \leftarrow$ sample from $\mathcal{N}(\boldsymbol{\phi}_l, \sigma_r^2)$
   - **Apply Transformations:**  
     Generate new parameters $\boldsymbol{\theta}'$ using the proposed transformations.
   - **Evaluate Objective:**  
     $$
     L' = L_{\mathrm{KL}}(\mathbf{X}, \mathcal{Q}(\boldsymbol{\theta}')) + \alpha \cdot \mathrm{MSE}(\mathbf{H}, \mathbf{H}_0)
     $$
   - **Accept or Reject:**  
     If $L' < L_{\mathrm{best}}$:
     - Update parameters: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta}'$
     - Store new transformations:
       - $\boldsymbol{\pi}_l \leftarrow \boldsymbol{\pi}_l'$
       - $\mathbf{s}_l \leftarrow \mathbf{s}_l'$
       - $\boldsymbol{\phi}_l \leftarrow \boldsymbol{\phi}_l'$
```


---


**Efficient Implementation:**
- Permutation by indexing (no matrix multiplication)
- Block-diagonal rotations (pairwise 2D rotations)
- Element-wise scaling with reciprocals
- Forward-pass only evaluation

</div>

---

## Limitations and Future Work

<div class="compact">

**Current Limitations:**
- **Rotation approximation:** Not exact invariance for non-linear activations (0.001% difference)
- **Memory constraints:** Activation matching limited to subset of layers
- **Calibration dependency:** Requires small dataset for optimization
- **OPT focus:** Experiments primarily on OPT models with ReLU

**Future Directions:**
- **Exact rotational invariance:** Explore architectures like LoRA where rotation is exact
- **Extended model families:** Apply to Transformer variants beyond OPT
- **Hardware optimization:** Develop efficient kernels for discovered invariances
- **Additional invariances:** Explore other types of model transformations

---

## Theoretical Extensions

<div class="compact">

**Theoretical Extensions:**
- **Formal analysis:** Theoretical guarantees for discrete search convergence
- **Invariance taxonomy:** Systematic categorization of model invariances
- **Quantization theory:** Connection between invariance and quantization error bounds

**Practical Applications:**
- **Deployment optimization:** Integration with inference frameworks
- **Edge computing:** Ultra-low-bit models for resource-constrained devices

</div>

---

## Conclusion

<div class="highlight">

**InvarExplore provides the first systematic framework for exploring model invariance in ultra-low-bit quantization with discrete search**

</div>

<div class="compact">

**Key Achievements:**
✅ Unified framework for permutation, scaling, and rotation invariance exploration
✅ Novel discrete search algorithm handling non-differentiable transformations
✅ Consistent add-on improvements over state-of-the-art quantization methods
✅ Significant gains in challenging ultra-low-bit (2-bit) setting
✅ Order of magnitude improvements for extreme 1-bit quantization
✅ Compatible with existing methods (GPTQ, AWQ, OmniQuant)

</div>

---

## Conclusion

<div class="compact">

**Impact Highlights:**
- 30-50% perplexity reduction for GPTQ and AWQ
- 3+ point reasoning accuracy improvements
- 85% memory savings with 2-bit quantization
- First successful permutation invariance exploration
- Lightweight approach requiring only forward passes

**Research Significance:**
- Opens new paradigm for systematic invariance exploration
- Demonstrates synergistic benefits of combined transformations
- Provides foundation for future quantization research
- Makes large language models more accessible through ultra-low-bit quantization

</div>

---

## Q&A


<div class="compact">

**Contact Information:**
- Paper: "Exploring Model Invariance with Discrete Search for Ultra-Low-Bit Quantization"
- Authors: Yuqiao Wen, Yanshuai Cao, Lili Mou
- Affiliations: University of Alberta & Amii, RBC Borealis
- Email: yq.when@gmail.com

**Key Takeaways:**
- Model invariance provides powerful tool for quantization improvement
- Discrete search enables exploration of non-differentiable transformations
- Permutation invariance significantly under-explored in previous work
- Systematic combination of invariances yields synergistic benefits
- Ultra-low-bit quantization achievable with proper invariance exploration
- Framework compatible and complementary to existing quantization methods

</div> 