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
    line-height: 1.2;
  }
  h1 { color: #1976d2; }
  h2 { color: #388e3c; }
  h3 { color: #f57c00; }
  .author { font-size: 0.9em; color: #666; }
  .highlight-box { background: #f0f8ff; padding: 15px; border-radius: 8px; margin: 10px 0; }
---

# Rethinking Post-Training Quantization: Introducing a Statistical Pre-Calibration Approach

<div class="author">

**Authors:** Alireza Ghaffari, Sharareh Younesian, Boxing Chen, Vahid Partovi Nia, Masoud Asgharian

**Affiliations:** 
- Department of Mathematics and Statistics, McGill University, Montreal, Canada
- Huawei Noah's Ark Lab, Montreal, Canada

**Contact:** alireza.ghaffari@mcgill.ca

**Keywords:** Post-training quantization (PTQ), Model Compression, Adaptive LASSO

</div>

---

## Problem Statement & Motivation

<div class="highlight-box">

**Challenge:** Traditional PTQ methods rely heavily on calibration data, but their effectiveness diminishes when deployment environment differs from calibration conditions

</div>

<div class="compact">

**Calibration-Based PTQ Limitations:**
- **Domain Dependency:** Performance drops when calibration data doesn't match target domain
- **Complex Optimization:** Calibration involves difficult post-quantization adjustments
- **Data Requirements:** Need representative calibration datasets
- **Robustness Issues:** Poor generalization across diverse deployment scenarios

**Traditional PTQ Framework:**
$$\arg\min_{\hat{\textbf{W}}} \| \textbf{W}\textbf{X} - \hat{\textbf{W}}\textbf{X} \|_2^2$$
- Adjust quantized weights $\hat{\textbf{W}}$ w.r.t. original weights $\textbf{W}$
- Requires activation data $\textbf{X}$ (calibration dependency)

</div>

<div class="highlight">

**Evidence:** Code-Llama quantization shows pre-calibration outperforms SpQR when calibration data nature differs from task requirements

</div>

---

## Overview: Weight-Adaptive Pre-Calibration
<div class="compact">
<div class="highlight">

**Key Innovation:** First statistical pre-calibration method that classifies weights without calibration data, serving as a robust precursor to traditional PTQ methods

</div>
</div>
<div class="compact">

**Core Framework:**
1. **Weight Classification:** Categorize weights into salient vs non-salient based on distribution preservation
2. **Pseudo Activations:** Eliminate calibration dependency using identity matrix properties
3. **Statistical Foundation:** Minimize KL divergence between original and quantized weight distributions
4. **Pre-Calibration Step:** Provide better initial point for subsequent calibration optimization

**Key Advantages:**
- **No Calibration Data Required:** Works purely with model weights
- **Robust Across Domains:** Consistent performance regardless of deployment environment  
- **Computationally Efficient:** 10× faster than AWQ, 100× faster than SpQR
- **Compatible Integration:** Can be combined with existing PTQ methods
- **Theoretical Foundation:** Adaptive LASSO as proxy for KL divergence minimization

</div>

---

## Mathematical Foundation: KL Divergence Optimization

<div class="formula">

**Core Optimization Problem:**
$$\arg\min_{\hat{\textbf{W}}} \| \textbf{W}\textbf{X} - \hat{\textbf{W}}\textbf{X} \|_2^2 + \lambda \mathbb{D}_{\text{KL}}( f_{{\textbf{W}}}\| f_{\hat{\textbf{W}}} )$$

**Where:**
- $f_{{\textbf{W}}}$: Distribution of original weights $\textbf{W}$
- $f_{\hat{\textbf{W}}}$: Distribution of quantized weights $\hat{\textbf{W}}$
- $\mathbb{D}_{\text{KL}}$: Kullback-Leibler divergence
- $\lambda$: Regularization parameter

**Key Insight:** Penalty term guides classification to preserve weight distribution, not for weight adjustment

</div>

<div class="compact">

**Theoretical Motivation:**
- Traditional methods focus on output preservation: $\textbf{W}\textbf{X} \approx \hat{\textbf{W}}\textbf{X}$
- Our approach focuses on distribution preservation: $f_{{\textbf{W}}} \approx f_{\hat{\textbf{W}}}$
- Ensures quantized model retains Shannon information content of original model
- Classification-based approach vs adjustment-based traditional methods

</div>

---

## Adaptive LASSO as Proxy Solution

<div class="formula">

**Adaptive LASSO Formulation:**
$$\arg\min_{\hat{\textbf{W}}} \| \textbf{W}\textbf{X} - \hat{\textbf{W}}\textbf{X} \|_2^2 + \lambda \sum_{i} \left |\frac{\hat w_i}{w_i} \right|$$

**Theoretical Claims:**

**Claim 1:** KL Divergence Approximation
$$\mathbb{D}_{\text{KL}}( f_{{\textbf{W}}}\| f_{\hat{\textbf{W}}}) \approx \mu_{\delta} \sum_{i} f'_{{\textbf{W}}}(w_i) + \mu_{\delta} \sum_{i} f''_{{\textbf{W}}}( w_i) (\hat w_i - w_i)$$

**Claim 2:** Adaptive LASSO Upper Bound
$$\left |\mu_{\delta} \sum_{i} f''_{{\textbf{W}}}( w_i) (\hat w_i - w_i) \right| \leq C \left ( \sum_{i} \left |\frac{\hat w_i}{w_i} \right| + 1 \right )$$

</div>

---

## Adaptive LASSO as Proxy Solution

<div class="compact">

**Key Properties:**
- **Relative Penalty:** $\left |\frac{\hat w_i}{w_i} \right|$ vs absolute penalty $|\hat w_i|$  
- **Gold Standard Guided:** Penalization guided by original weights
- **Weight Classification:** Used only for salient/non-salient classification, not shrinkage

</div>

---

## Pseudo Activations: Eliminating Calibration Dependency

<div class="formula">

**Pseudo Activation Assumption:**
$$\textbf{X}\textbf{X}^\top = b\textbf{I}$$
where $b$ is a constant and $\textbf{I}$ is the identity matrix

**Loss Function Expansion:**
$$\mathcal{L} = b\|{\textbf{W}}\|_2^2 - 2b\hat{\textbf{W}} \textbf{W}^\top + b\|\hat{\textbf{W}}\|_2^2 + \lambda \sum_{i} \left|\frac{\hat w_i}{w_i}\right|$$

**Simplified Form (original weights $\textbf{W}$ constant):**
$$\mathcal{L} = b\|\hat{\textbf{W}}\|_2^2 - 2b\hat{\textbf{W}} \textbf{W}^\top + \lambda \sum_{i} \left|\frac{\hat w_i}{w_i}\right|$$

</div>

---
## Pseudo Activations: Eliminating Calibration Dependency
<div class="compact">

**Implementation Benefits:**
- **No Calibration Data:** Eliminates need for activation matrices
- **Mathematical Elegance:** Reduces to soft-thresholding problem
- **Computational Efficiency:** Lightweight algorithm requiring only weight analysis
- **Orthogonal Matrix Property:** Leverages $\textbf{X}\textbf{X}^\top = b\textbf{I}$ for simplification

</div>

---

## Weight Classification Algorithm

<div class="compact">

**Soft-Thresholding Based Classification:**

```
Algorithm: Weight-Adaptive Pre-Calibration
Input: Original weights W, outlier ratio α
Output: Salient weight classification

1. For each weight group:
   - Compute weight magnitudes |wi|
   - Apply soft-thresholding with adaptive penalty |ŵi/wi|
   - Classify top α% as salient weights
   - Store indices of salient weights

2. Quantization:
   - Salient weights: Higher precision (e.g., 4-bit)
   - Non-salient weights: Lower precision (e.g., 3-4 bit)
   - Store location indices using log₂(g) bits per group

3. Average bits calculation:
   bavg = (bC + 2×16/g)×(1-α) + (bO + log₂g + 2×16/g)×α
```
---
## Weight Classification Algorithm
**Key Features:**
- **Unstructured Classification:** Salient weights identified anywhere in weight tensors
- **Index Tracking:** Efficient storage using group-wise indexing
- **Clipping Integration:** Can combine with 90-95% clipping for 3-bit quantization


---

## Theoretical Analysis: KL Divergence Proxy

<div class="formula">

**Proof Outline for Claim 1:**

**Quantization Error Model:**
$$\hat{w}_i = w_i + \delta_i$$
where $\delta_i$ is quantization error with mean $\mu_{\delta}$ and small variance $\sigma^2_{\delta}$

**Distribution Convolution:**
$$f_{\hat{\textbf{W}}}(\hat w) = (f_{{\textbf{W}}} \ast f_{\delta})(\hat w) = \int_{-\infty}^{\infty}f_{{\textbf{W}}}(\hat w-x)f_{\delta}(x)dx$$

**Taylor Expansion:**
$$f_{\hat{\textbf{W}}}(\hat w) \approx f_{{\textbf{W}}}(\hat w) - \mu_{\delta}\frac{f'_{{\textbf{W}}}(\hat w)}{f_{{\textbf{W}}}(\hat w)}$$

**KL Divergence Approximation:**
$$\mathbb{D}_{\text{KL}}( f_{{\textbf{W}}}\| f_{\hat{\textbf{W}}}) \approx \mu_{\delta} \sum_{i} f'_{{\textbf{W}}}(w_i) + \mu_{\delta} \sum_{i} f''_{{\textbf{W}}}( w_i) (\hat w_i - w_i)$$

</div>

---

## Experimental Setup

<div class="compact">

**Model Evaluation:**
- **LLaMA Family:** LLaMA-7B/13B/30B, LLaMA2-7B/13B  
- **Other Models:** Code-LLaMA-7B/13B, OPT-6.7B/13B/30B, Falcon-7B/40B
- **Quantization Settings:** 4-bit and 3-bit with group size 128

**Baseline Comparisons:**
- **RTN:** Round-to-nearest baseline
- **GPTQ:** Sequential weight quantization with compensation
- **AWQ:** Activation-aware weight quantization
- **OmniQuant:** Learnable scaling coefficients  
- **SpQR:** Salient weight separation with FP16 storage

**Evaluation Metrics:**
- **Perplexity:** WikiText-2, C4 datasets (sequence length 2048)
- **Zero-shot Tasks:** ARC-C/E, HellaSwag, WinoGrande, PIQA
- **Coding Tasks:** HumanEval, MBPP (for Code-LLaMA)
- **Quantization Time:** Computational efficiency comparison

**Implementation Details:**
- Row-wise group quantization with soft-thresholding
- Salient weight ratio α: 5-9% depending on model size
- Index tracking using log₂(group_size) bits per salient weight

</div>

---

## Results: Perplexity Performance

<div class="compact">

**WikiText-2 Perplexity Results (4-bit quantization):**

| Model | FP16 | RTN | GPTQ | AWQ | OmniQuant | SpQR | Pre-calibration |
|-------|------|-----|------|-----|-----------|------|-----------------|
| **LLaMA-7B** | 5.67 | 5.96 | 5.83 | 5.78 | 5.77 | **5.73** | 5.78 |
| **LLaMA-13B** | 5.09 | 5.25 | 5.20 | 5.18 | 5.17 | **5.13** | **5.15** |
| **LLaMA-30B** | 4.10 | 4.23 | 4.22 | 4.21 | 4.19 | **4.14** | **4.16** |
| **LLaMA2-7B** | 5.47 | 5.72 | 5.61 | 5.60 | 5.58 | **5.52** | 5.60 |
| **LLaMA2-13B** | 4.88 | 4.98 | 4.99 | 4.97 | 4.95 | **4.92** | **4.93** |

</div>

<div class="highlight-box">

**Key Achievements:**
- Competitive with SpQR performance without requiring calibration data
- Consistent improvements over RTN, GPTQ, and AWQ across all model sizes  
- Particularly strong performance on larger models (13B, 30B)
- Similar results extend to 3-bit quantization and other model families

</div>

---

## Results: Zero-Shot Task Performance

<div class="compact">

**Zero-Shot Common Sense Reasoning (4-bit quantization):**

| Model | Method | ARC-C | ARC-E | HellaSwag | WinoGrande | PIQA | Average |
|-------|--------|-------|-------|-----------|------------|------|---------|
| **LLaMA-7B** | FP16 | 41.89 | 75.25 | 56.95 | 69.93 | 78.67 | 64.54 |
| | RTN | **42.92** | 74.54 | 56.29 | 70.01 | 78.18 | 64.39 |
| | AWQ | 41.13 | 75.00 | 56.44 | 69.14 | 77.86 | 63.91 |
| | SpQR | 41.72 | 75.21 | 56.65 | 69.61 | **79.05** | 64.45 |
| | **Pre-calibration** | 42.15 | **75.34** | **56.72** | **70.17** | 78.56 | **64.59** |

| **LLaMA2-7B** | Pre-calibration | 43.17 | **76.39** | **57.12** | **69.77** | **77.97** | **64.88** |
| | SpQR | **44.28** | 76.14 | 56.95 | 68.51 | 77.42 | 64.66 |

</div>

<div class="highlight">

**Consistent Improvements:** Pre-calibration achieves best average performance across multiple reasoning tasks, demonstrating robustness without calibration data

</div>

---

## Results: Efficiency and Robustness

<div class="two-columns">

**Quantization Time Comparison:**
| Model | AWQ | SpQR | Pre-calibration | Speedup |
|-------|-----|------|-----------------|---------|
| LLaMA-7B | 838s | 10,901s | **57s** | **15× vs AWQ** |
| LLaMA-13B | 1,608s | 20,502s | **116s** | **14× vs AWQ** |
| LLaMA-30B | 3,740s | 24,069s | **470s** | **8× vs AWQ** |

**Key Efficiency Benefits:**
- 10-15× faster than AWQ
- 100× faster than SpQR  
- No calibration data loading/processing
- Simple soft-thresholding algorithm

</div>

<div class="two-columns">

**Code-LLaMA Robustness Results:**
| Model | Method | HumanEval pass@1 | MBPP pass@1 |
|-------|--------|------------------|-------------|
| **Code-LLaMA-7B** | FP16 | 29.63 | 25.87 |
| | SpQR | 29.94 | 27.59 |
| | **Pre-calibration** | **30.34** | **28.03** |

**Robustness Evidence:**
- Outperforms SpQR when calibration data differs from task domain
- No dependency on calibration data selection
- Deterministic behavior (no stochastic components)

</div>

---

## Comparison with Related Work

<div class="compact">

**vs Traditional PTQ Methods:**
- **GPTQ/AWQ/OmniQuant:** Require calibration data
- **Our Approach:** Works purely with weight analysis
- **Performance:** Competitive results without calibration dependency
- **Efficiency:** Significantly faster quantization times

**vs SpQR:**
- **Similar Philosophy:** Both identify and preserve salient weights
- **Key Difference:** SpQR uses calibration data, we use statistical analysis
- **Performance:** Comparable perplexity and task performance
- **Robustness:** Our method more robust across domains

</div>

<div class="compact">

**Theoretical Contributions:**
- **First Statistical Pre-calibration:** Novel paradigm for PTQ
- **KL Divergence Framework:** Theoretical foundation for weight classification
- **Adaptive LASSO Connection:** Rigorous mathematical justification
- **Pseudo Activations:** Elegant solution to eliminate calibration dependency

**Practical Advantages:**
- **No Calibration Data Required:** Eliminates data dependency
- **Domain Robustness:** Consistent across deployment scenarios
- **Computational Efficiency:** Orders of magnitude faster
- **Integration Capability:** Can enhance existing PTQ methods

</div>

---

## Algorithm Integration and Extensions

<div class="compact">

**Pre-Calibration as Initial Point:**
- Traditional PTQ: Quantization → Calibration
- Our Approach: Pre-Calibration → Quantization → (Optional) Calibration
- Better starting point significantly improves final calibration outcomes
- Some cases: Pre-calibration alone outperforms full calibration methods

**Flexible Framework Extensions:**
- **Divergence Measures:** Can use other f-divergence measures beyond KL
- **Regularization Penalties:** Adaptive framework for different penalty functions
- **Clipping Integration:** Combined with 90-95% clipping for 3-bit quantization
- **Group Quantization:** Compatible with various group sizes and structures

**Memory Efficiency Considerations:**
$$b_{\text{avg}} = (b_{\text{C}} + \frac{2 \times 16}{g}) \times (1-\alpha) + (b_{\text{O}} + \log_2 g + \frac{2 \times 16}{g}) \times \alpha$$

Where:
- $b_{\text{C}}$: Non-salient weight bits, $b_{\text{O}}$: Salient weight bits
- $g$: Group size, $\alpha$: Salient weight ratio
- Index tracking adds only $\log_2 g$ bits per salient weight

</div>

---

## Technical Contributions

<div class="compact">

**1. Statistical Pre-Calibration Framework**
- First method to approach PTQ through statistical weight classification
- KL divergence minimization for distribution preservation
- Theoretical foundation connecting information theory to quantization

**2. Calibration-Free Weight Analysis**
- Pseudo activation technique eliminating calibration dependency
- Adaptive LASSO as rigorous proxy for KL divergence optimization
- Mathematical proof of equivalence under reasonable assumptions

**3. Efficient Classification Algorithm**
- Soft-thresholding based salient weight identification
- Group-wise index tracking for memory efficiency
- 10-100× speedup over calibration-based methods

**4. Robust Deployment Strategy**
- Domain-independent quantization performance
- Consistent results across diverse evaluation scenarios
- Foundation for enhanced PTQ pipeline design

**5. Integration Compatibility**
- Can serve as pre-calibration step for existing methods
- Flexible framework for different divergence measures
- Compatible with various quantization bit-widths and group sizes

</div>

---

## Limitations and Future Work

<div class="compact">

**Current Limitations:**
- **Model Architecture Focus:** Primarily evaluated on transformer-based LLMs
- **Group Size Dependency:** Effectiveness varies with quantization group size
- **Bit-width Range:** Most effective for 3-4 bit quantization settings
- **Theoretical Assumptions:** Requires small quantization error assumption for theoretical guarantees

**Future Research Directions:**
- **Extended Model Coverage:** Apply to other architectures (CNNs, RNNs, etc.)
- **Ultra-low Bit Quantization:** Explore 1-2 bit quantization scenarios
- **Dynamic Thresholding:** Adaptive α selection based on layer characteristics
- **Hardware Optimization:** Develop efficient kernels for deployment

**Methodological Extensions:**
- **Advanced Divergences:** Explore other f-divergence measures beyond KL
- **Structured Sparsity:** Combine with structured pruning techniques
- **Online Adaptation:** Dynamic weight classification during inference
- **Multi-objective Optimization:** Balance between accuracy, speed, and memory

**Practical Applications:**
- **Edge Deployment:** Optimize for resource-constrained environments
- **Federated Learning:** Robust quantization for distributed settings
- **Domain Adaptation:** Leverage robustness for cross-domain deployment

</div>

---

## Conclusion

<div class="highlight">

**Rethinking PTQ Pipeline:** Introduced first statistical pre-calibration approach that fundamentally shifts PTQ from calibration-dependent to weight-analysis based methodology

</div>

<div class="compact">

**Key Achievements:**
✅ **Novel Paradigm:** Statistical weight classification without calibration data
✅ **Theoretical Foundation:** Rigorous KL divergence minimization with Adaptive LASSO proxy
✅ **Computational Efficiency:** 10-100× faster quantization than existing methods
✅ **Robust Performance:** Consistent results across diverse deployment scenarios
✅ **Competitive Accuracy:** Matches SpQR performance without calibration dependency
✅ **Integration Capability:** Enhanced starting point for traditional PTQ methods

**Impact Significance:**
- **Deployment Flexibility:** Eliminates calibration data requirements
- **Domain Robustness:** Consistent performance regardless of target environment
- **Efficiency Gains:** Orders of magnitude speedup in quantization process
- **Theoretical Advancement:** Statistical foundation for quantization research
- **Practical Value:** Ready for integration with existing PTQ frameworks

**Research Contribution:**
First comprehensive framework demonstrating that statistical analysis of weights alone can achieve competitive quantization results, opening new research directions for calibration-free PTQ methods and providing robust foundation for efficient LLM deployment across diverse environments.

</div>

---

## Q&A

<div class="highlight">

**Thank you for your attention!**

Questions and Discussion

</div>

<div class="compact">

**Contact Information:**
- Paper: "Rethinking Post-Training Quantization: Introducing a Statistical Pre-Calibration Approach"
- Affiliations: McGill University & Huawei Noah's Ark Lab

**Key Takeaways:**
- Statistical pre-calibration provides robust alternative to calibration-dependent PTQ
- KL divergence minimization through Adaptive LASSO enables effective weight classification
- Pseudo activations eliminate calibration data requirements while maintaining performance
- 10-100× speedup demonstrates practical value for efficient LLM deployment
- Framework establishes foundation for next generation of robust quantization methods
- Pre-calibration paradigm can enhance existing PTQ methods as improved starting point

</div> 