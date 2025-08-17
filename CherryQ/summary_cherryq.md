---
marp: true
theme: default
paginate: true
style: |
  section {
    font-size: 22px;
    padding: 40px;
  }
  h1 {
    color: #2563eb;
    border-bottom: 3px solid #2563eb;
    font-size: 2.2em;
    margin-bottom: 0.5em;
  }
  h2 {
    color: #dc2626;
    font-size: 1.4em;
    margin: 0.8em 0 0.4em 0;
  }
  h3 {
    font-size: 1.1em;
    margin: 0.6em 0 0.3em 0;
  }
  .two-columns {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 30px;
  }
  .highlight {
    background: #fef3c7;
    padding: 8px;
    border-radius: 6px;
    border-left: 4px solid #f59e0b;
    margin: 0.5em 0;
    font-size: 0.9em;
  }
  .formula {
    background: #f0f9ff;
    padding: 10px;
    border-radius: 6px;
    border-left: 4px solid #3b82f6;
    font-family: 'Times New Roman', serif;
    margin: 0.5em 0;
    font-size: 0.85em;
  }
  ul, ol {
    margin: 0.5em 0;
    padding-left: 1.2em;
  }
  li {
    margin: 0.2em 0;
  }
  table {
    font-size: 0.8em;
    margin: 0.5em 0;
  }
  .compact {
    font-size: 0.85em;
    line-height: 1.3;
  }
---

# CherryQ: Parameter Heterogeneity and Quantization in Large Language Models

### Wanyun Cui, Qianle Wang
### Shanghai University of Finance and Economics

---

# Motivation: Why Are LLMs Robust to Quantization?

## **The Mystery**
- LLMs show surprising robustness to quantization errors
- Even simple 4-bit round-to-nearest doesn't significantly degrade performance
- **Question**: What causes this robustness?

<div class="highlight">
The answer lies in "Parameter Heterogeneity" - significant variation in how different parameters affect model performance under quantization.
</div>

---

# Parameter Heterogeneity: The Key Discovery

<div class="two-columns">
<div>

### **99% Normal Parameters**
- Minimal impact on model performance
- Can be aggressively quantized
- Explain LLM robustness to quantization

### **<1% Cherry Parameters**  
- Disproportionately large influence
- 50-300x higher impact than normal parameters
- Key to reducing quantization errors

</div>
<div>

**Universal Phenomenon:**
- Across model scales (7B, 13B)
- Across model families (LLaMA, Mistral, Gemma)
- Both base and chat models (Vicuna)

</div>
</div>

---

# Measuring Parameter Impact

**Second-order Taylor approximation for parameter perturbation $\Delta$:**<div class="formula">
$$\mathbf{L}(w_i + \Delta) - \mathbf{L}(w_i) = g_i\Delta + \frac{1}{2}\mathbf{H}_{ii}\Delta^2 + O(\Delta^2)$$

For well-converged models, $g_i \approx 0$:
$$\mathbf{L}(w_i + \Delta) - \mathbf{L}(w_i) \approx \frac{1}{2}\mathbf{H}_{ii}\Delta^2$$
</div>

**Efficient computation using Fisher Information Matrix:**<div class="formula">
$$\mathbf{H}_{ii} = \mathbf{F}_{ii} = \mathbb{E}[g_i^2]$$
</div>

---

# Heterogeneity Score: Quantifying Parameter Disparity

Heterogeneity Score<div class="formula">
$$\text{Heterogeneity Score}(f) = \frac{\text{Mean}(f(w_i)_{\text{top 1\%}})}{\text{Max}(f(w_i)_{\text{bottom 99\%}})}$$
</div>

**Comparison of metrics:**
- **Impact-based**: Highest heterogeneity scores
- **Weight-based**: Lower discrimination
- **Activation-based**: Lower discrimination

**Data Independence**: Cherry parameters identified by impact metric show 60-90% overlap across different datasets!

---

# CherryQ: Mixed-Precision Quantization Strategy

## **Core Idea**
- **Cherry parameters**: Preserve in high precision (FP16)
- **Normal parameters**: Aggressively quantize to low bits

## **Challenge**: Simultaneous optimization
- Post-Training Quantization (PTQ) can't jointly optimize mixed precisions
- Need end-to-end optimization of both parameter types

---

# CherryQ Algorithm

<div class="compact">

**Key Innovation**: Unified backpropagation for mixed-precision parameters

1. **Identify cherry parameters**: Top 1/256 parameters by impact metric $\mathbf{H}_{ii}$
2. **Cherry parameters**: Standard gradient descent (FP16)
3. **Normal parameters**: Straight-Through Estimator (STE) for quantized gradients

</div>

Algorithm<div class="formula">
Cherry: $\mathbf{C} \leftarrow \mathbf{C} - \eta \frac{\partial L}{\partial \mathbf{C}}$

Normal: $\mathbf{N} \leftarrow \mathbf{N} - \eta \cdot \text{STE}(\frac{\partial L}{\partial \mathbf{N}})$
</div>

---

# Implementation Details

## **Parameter Representation**
- **Cherry parameters**: Top 1/256 per row, stored in FP16
- **Storage overhead**: Minimal (need INT16 indices)
- **Normal parameters**: Full-range symmetric MinMax quantization with grouping

## **Training Strategy**
- **Base models**: C4 dataset (50k samples)
- **Chat models**: ShareGPT dataset (20k samples)
- **End-to-end optimization** via quantization-aware training

---

# Experimental Results: Perplexity

## **3-bit Quantization on LLaMA2**

| Method | LLaMA2-7B |  | LLaMA2-13B |  |
|--------|-----------|--|------------|--|
|        | C4 | Wiki2 | C4 | Wiki2 |
| **FP16** | 6.97 | 5.47 | 6.47 | 4.88 |
| GPTQ | 8.28 | 6.74 | 7.24 | 5.63 |
| AWQ | 7.84 | 6.24 | 6.94 | 5.32 |
| OmniQuant | 7.75 | 6.03 | 6.98 | 5.28 |
| **CherryQ** | **7.39** | **5.93** | **6.80** | **5.26** |

**Consistently lowest perplexity across all settings!**

---

# Experimental Results: Downstream Tasks

## **3-bit LLaMA2-7B on HuggingFace OpenLLM Leaderboard**

| Method | HellaSwag | Winogrande | ARC | TruthfulQA | GSM8K | MMLU | **Avg** |
|--------|-----------|------------|-----|------------|-------|------|---------|
| **FP16** | 78.6 | 74.0 | 53.2 | 38.8 | 14.5 | 46.7 | **51.0** |
| QAT | 75.5 | 71.6 | 49.2 | 37.3 | 7.3 | 40.6 | 46.9 |
| GPTQ | 73.9 | 71.7 | 48.6 | 38.8 | 8.1 | 39.4 | 46.8 |
| **CherryQ** | **77.0** | **71.8** | **50.6** | **38.6** | **10.4** | **43.9** | **48.7** |

**Best performance across almost all tasks!**

---

# Ablation Study: Impact vs Other Metrics

## **Heterogeneity Scores Across Different LLMs**

**Impact-based metric consistently shows highest heterogeneity scores:**
- Better distinguishes cherry vs normal parameters
- Higher discriminative capability leads to better quantization performance

**Experimental validation**: Models using impact-based cherry selection achieve lowest perplexity scores compared to weight-based or activation-based selection.

---

# Key Results Summary

<div class="two-columns">
<div>

### **Performance Gains**
- **3-bit quantization**: Significant perplexity improvements
- **Downstream tasks**: Best average scores
- **4-bit quantization**: Competitive with SOTA methods

</div>
<div>

### **Efficiency**
- **Storage**: Minimal overhead for cherry indices
- **Computation**: End-to-end optimization
- **Universality**: Works across model families and scales

</div>
</div>

**Notable**: 3-bit Vicuna-1.5 achieves performance comparable to 16-bit baseline!

---

# Understanding Mixed-Precision Success

## **Four Key Questions Answered:**

1. **Why are LLMs robust to quantization?**
   → 99% normal parameters have minimal impact

2. **Why is mixed-precision effective?**
   → Addresses the critical <1% cherry parameters

3. **How to find optimal parameter selection?**
   → Impact-based metric shows highest heterogeneity

4. **How to optimize mixed-precision quantization?**
   → CherryQ's unified backpropagation framework

---

# Key Contributions

1. **Parameter Heterogeneity Discovery**: Systematic analysis revealing 99% normal vs <1% cherry parameters across LLMs

2. **Impact-based Cherry Selection**: Demonstrates superior discriminative capability over weight/activation metrics

3. **CherryQ Algorithm**: End-to-end mixed-precision optimization via unified backpropagation

4. **Empirical Validation**: SOTA results on 2-bit, 3-bit, and 4-bit quantization across multiple models and tasks

5. **Theoretical Foundation**: Explains LLM quantization robustness and mixed-precision effectiveness

---

# Technical Innovation: Unified Optimization

<div class="highlight">
**Key Challenge**: Traditional PTQ cannot jointly optimize mixed-precision parameters because early-quantized parameters cannot adapt to later cherry parameter updates.
</div>

**CherryQ Solution**:
- Cherry parameters: Continuous high-precision updates
- Normal parameters: STE-based quantized updates  
- Simultaneous optimization enables both parameter types to reach optimum

**Result**: Superior performance compared to sequential quantization approaches

---

# Future Directions & Impact

- **Broader applicability**: Parameter heterogeneity likely exists in other model architectures
- **Hardware optimization**: Mixed-precision aware accelerators
- **Theoretical analysis**: Deeper understanding of parameter importance distributions
- **Practical deployment**: Enables efficient LLM deployment with minimal performance loss

<div class="highlight">
CherryQ provides both theoretical insights into LLM quantization robustness and a practical algorithm achieving SOTA mixed-precision quantization results.
</div>
