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

# CBQ: Cross-Block Quantization for Large Language Models

### Xin Ding, Xiaoyu Liu, Zhijun Tu, Yun Zhang, Wei Li, Jie Hu, Hanting Chen, Yehui Tang, Zhiwei Xiong, Baoqun Yin, Yunhe Wang

---

# Motivation: The Error Accumulation Problem

## **Current PTQ Limitations**
- **Layer-by-layer quantization**: Only considers individual layers
- **Block-by-block quantization**: Ignores dependencies across blocks
- **Severe error accumulation** in low-bit settings (W4A4, W2A16)

<div class="highlight">
Existing methods focus on handling outliers within one layer/block, ignoring cross-block dependencies and leading to accumulated errors across the entire model.
</div>

---

# The Evolution of Quantization Strategies

<div class="two-columns">
<div>

### Traditional Approaches:
1. **Layer-by-layer**: SmoothQuant
2. **Block-by-block**: OmniQuant

</div>
<div>

### CBQ Innovation:
3. **Cross-block**: Model dependencies across multiple blocks with overlapping sliding windows

</div>
</div>

**Key insight**: Block outputs serve as inputs to subsequent blocks - dependencies must be modeled!

---

# CBQ Framework Overview

CBQ introduces three key innovations:

1. **Cross-Block Dependency (CBD)**: Sliding window optimization with overlapping blocks
2. **Coarse-to-Fine Preprocessing (CFP)**: Systematic outlier detection and suppression
3. **LoRA-Rounding**: Efficient adaptive weight rounding via low-rank decomposition

<div class="highlight">
Unified framework that jointly optimizes step sizes, rounding matrices, and outlier suppression across multiple blocks
</div>

---

# Cross-Block Dependency (CBD)


**Problem Formulation**<div class="formula">
$$\min_{S_X^{i,k}, S_W^{i,k}, \Delta_W^{i,k}} \mathbb{E}(T_{i,k}(W^{i,k}, X^{i,k}), T_{i,k}(Q(W^{i,k}), Q(X^{i,k})))$$
</div>

Where $T_{i,k}$ represents blocks from $i$ to $k$ within sliding window.

## **Homologous Reconstruction**
- Input quantized output from previous block into full-precision current block
- Minimize reconstruction error between homologous outputs
- Combines normal reconstruction ($\mathcal{L}_{norm\_rec}$) and homologous reconstruction ($\mathcal{L}_{homo\_rec}$)

---

# Loss Function Design

Loss Function Design<div class="formula">
$$\mathcal{L}_{rec} = \mathcal{L}_{norm\_rec} + \mathcal{L}_{homo\_rec}$$

$$\mathbb{E}(h_1, h_2) = ||h_1 - h_2||_2 + D_{KL}(\sigma(h_1), \sigma(h_2))$$
</div>

**Key components:**
- **L2 distance**: Captures spatial reconstruction error
- **KLD**: Matches distribution, suppresses outliers in feature space
- **Homologous scheme**: Reduces reconstruction difficulty

---

# Coarse-to-Fine Preprocessing (CFP)

## **Two-Stage Outlier Detection**

### **Coarse-grained**: Quartile-based range detection
- Use IQR (Interquartile Range) to identify potential outliers
- $T = Q_3 + \lambda_1 \cdot IQR$

### **Fine-grained**: Distribution-based precise localization
- Minimize intra-group variance, maximize inter-group distance
- $M = M_{inter} - \lambda_2 \cdot M_{intra}$

**Result**: Truncate weight outliers, equivalently scale activation outliers

---

# LoRA-Rounding for Weight Quantization


**Problem**: AdaRound is inefficient for billion-parameter LLMs<div class="formula">
$$\Delta_W = \text{Clip}(\text{Sigmoid}(V)(\zeta - \gamma) + \gamma, 0, 1)$$

**Traditional**: $V \in \mathbb{R}^{d \times k}$ (full matrix)

**LoRA-Rounding**: $V = A_1 \times A_2$ where $A_1 \in \mathbb{R}^{d \times r}, A_2 \in \mathbb{R}^{r \times k}$
</div>

**Benefits**:
- Parameters reduced from $d \times k$ to $(d + k) \times r$
- Significant memory and speed improvements
- Maintains quantization accuracy

---

# Algorithm: CBQ Optimization

<div class="compact">

**Input**: Sliding window of blocks, calibration data
**Output**: Optimized quantization parameters

1. **Preprocessing**: Apply CFP to detect and handle outliers
2. **Sliding Window**: Process blocks $i$ to $k$ jointly
3. **Joint Optimization**: 
   - Learn step sizes $S_X, S_W$
   - Learn LoRA matrices $A_1, A_2$ for rounding
   - Minimize combined loss: $\mathcal{L}_{total} = \mathcal{L}_{rec} + \gamma \mathcal{L}_{round}$
4. **Slide Window**: Move to next block set with overlap

</div>

---

# Experimental Results: Accuracy

## **Zero-shot Tasks (W4A4 quantization)**

| Model | Method | PIQA | HellaSwag | ARC-C | ARC-E |
|-------|--------|------|-----------|-------|-------|
| LLAMA1-30B | OmniQuant | 71.21 | 64.65 | 34.47 | 49.45 |
| LLAMA1-30B | **CBQ** | **76.33** | **72.74** | **42.92** | **54.50** |
| LLAMA1-65B | OmniQuant | 71.81 | 66.81 | 35.92 | 48.02 |
| LLAMA1-65B | **CBQ** | **77.69** | **76.65** | **43.25** | **56.01** |

**Significant improvements across all models and tasks!**

---

# Experimental Results: Perplexity

## **Language Generation (Lower is Better)**

| Model | Bits | Method | C4 | WikiText-2 |
|-------|------|--------|-----|------------|
| LLAMA1-65B | W4A16 | OmniQuant | 5.68 | 3.62 |
| LLAMA1-65B | W4A16 | **CBQ** | **5.62** | **3.59** |
| LLAMA1-65B | W2A16 | OmniQuant | 7.78 | 6.01 |
| LLAMA1-65B | W2A16 | **CBQ** | **7.42** | **5.25** |

CBQ consistently outperforms state-of-the-art methods across bit-widths.

---

# Ablation Study Results

<div class="two-columns">
<div>

### Cross-Block Dependency
| Blocks | Overlap | C4 | Wiki |
|--------|---------|-----|------|
| 1 | ✗ | 14.57 | 11.98 |
| 2 | ✗ | 14.23 | 11.35 |
| 2 | ✓ | **13.29** | **10.63** |

</div>
<div>

### LoRA-Rounding vs Traditional
| Method | C4 | Wiki | GPU (GB) |
|--------|-----|------|----------|
| w/o Rounding | 14.32 | 11.46 | 18.83 |
| w/ Rounding | 13.86 | 10.98 | 27.73 |
| **LoRA-Rounding** | **13.29** | **10.63** | **21.01** |

</div>
</div>

---

# Efficiency Analysis

## **Training Time Comparison**

| Model | OmniQuant | QLLM | **CBQ** |
|-------|-----------|------|---------|
| LLAMA-7B | 1.6h | 1.05h | **0.9h** |
| LLAMA-13B | 3.3h | 1.79h | **1.45h** |
| LLAMA-30B | 7.3h | - | **2.1h** |
| LLAMA-65B | 14.4h | 9.05h | **4.3h** |

**CBQ achieves superior performance with faster training, especially for larger models**

---

# Key Contributions

1. **Unified PTQ framework** with cross-block reconstruction to reduce accumulated errors
2. **Coarse-to-fine preprocessing** for systematic outlier detection and suppression
3. **LoRA-Rounding technique** for efficient adaptive weight quantization
4. **State-of-the-art results** on ultra-low bit quantization (W4A4, W2A16, W4A8)
5. **Improved efficiency** - faster training than existing block-wise methods

---

# Technical Innovations Summary

<div class="two-columns">
<div>

### **Cross-Block Modeling**
- Sliding windows with overlap
- Homologous reconstruction
- L2 + KLD loss combination

</div>
<div>

### **Efficient Implementation**
- Low-rank weight rounding
- Quartile-based outlier detection
- Joint parameter optimization

</div>
</div>

**Result**: First method to achieve competitive W4A4 quantization while maintaining training efficiency

---

# Future Directions & Impact

- **Deployment ready**: Enables practical ultra-low bit LLM deployment
- **Scalable**: Efficiency improvements more pronounced for larger models
- **General framework**: Can be extended to other architectures
- **Hardware acceleration**: Ultra-low bits enable better hardware utilization

<div class="highlight">
CBQ advances the state-of-the-art in post-training quantization, making billion-parameter LLMs more accessible through efficient compression without significant quality loss.
</div>