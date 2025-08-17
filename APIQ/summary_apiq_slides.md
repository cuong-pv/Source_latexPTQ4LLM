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
    color: #059669;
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
    font-size: 0.80em;
    line-height: 1.1;
  }
  .figure-note {
    background: #f0f9ff;
    padding: 8px;
    border-radius: 6px;
    border-left: 4px solid #3b82f6;
    margin: 0.5em 0;
    font-size: 0.8em;
    font-style: italic;
  }
---

# APIQ Enhancement: Saliency-Aware Partial Retraining
## Ultra-Low-Bit Quantization with Improved ApiQ

### Deyu Cao¹, Samin Aref²
#### ¹The University of Tokyo, ²University of Toronto

---

# The Ultra-Low-Bit Quantization Challenge

## **Current State of LLM Quantization**

<div class="compact">

**4-bit quantization**: Nearly perfect performance preservation
**3-bit and below**: Substantial performance degradation

</div>

## **The QAT vs PTQ Trade-off**

<div class="two-columns">

<div>

**Quantization-Aware Training (QAT)**:
- ✅ Better accuracy preservation
- ❌ Computationally intensive
- ❌ Requires extensive retraining

</div>

<div>

**Post-Training Quantization (PTQ)**:
- ✅ Fast and efficient
- ❌ Poor ultra-low-bit performance
- ❌ Limited by heuristics

</div>

</div>

<div class="highlight">

**The Gap**: Need for efficient methods that achieve QAT-level accuracy with PTQ-level efficiency in ultra-low-bit regimes (2-3 bits)

</div>

---

# ApiQ: The Foundation Method

## **Activation-preserved initialization of Quantized LLMs**

<div class="compact">

**Core Innovation**: Joint optimization of quantization parameters and LoRA initialization
- Preserves activations of full-precision model
- Block-wise sequential optimization
- Prevents error accumulation across layers

</div>

<div class="formula">

$$\arg\min_{Q_s, A_s, B_s} \left\| \mathcal{F}(\mathbf{W}_s, \mathbf{X}) - \mathcal{F}(\mathbf{Q}_s, \mathbf{A}_s, \mathbf{B}_s, \mathbf{X}^q) \right\|$$

</div>

<div class="compact">

Where:
- **𝒻**: Transformer block mapping function
- **W_s**: Original weights in block s
- **Q_s, A_s, B_s**: Quantized weights and LoRA matrices
- **X**: Input to block, **X^q**: Input to quantized block

</div>

## **ApiQ Advantages**

<div class="compact">

- Superior 2-3 bit performance over QLoRA, LoftQ
- Block-wise training reduces memory requirements  
- Outperforms strong PTQ baselines (OmniQuant, AWQ)

</div>

---

# Problem Identification: ApiQ Limitations

## **Overfitting in Ultra-Low-Bit Regimes**

<div class="figure-note">

*Available visualization: Comparison of perplexities between methods on WikiText-2 and C4 datasets showing overfitting gap*

</div>

<div class="compact">

**Evidence of overfitting**:
- Large perplexity gap between WikiText-2 and C4 datasets
- Gap larger than full-precision model
- Performance degradation on out-of-distribution data

**Root cause analysis**:
- Exclusive reliance on output preservation
- Dependency on calibration data quality/size
- No weight-level regularization

</div>

## **Limitations of Existing Approaches**

<div class="compact">

**Naive solutions attempted**:
- ❌ **Reducing training epochs**: Degrades in-distribution performance
- ❌ **Increasing calibration data**: Higher computational costs
- ❌ **Standard weight preservation**: Ineffective for ultra-low bits

</div>

---

# Preliminary Investigation: QAT Integration

## **Hypothesis**: Combine expressive QAT quantization with ApiQ efficiency

### **Attempt 1: ApiQ + BinaryMoS (1-bit)**

<div class="compact">

**BinaryMoS**: Mixture-of-experts approach with multiple scaling factors
**Integration**: Replace ApiQ quantization with BinaryMoS formulation
**Result**: ❌ Substantially worse than original BinaryMoS

</div>

### **Attempt 2: ApiQ + DB-LLM (2-bit)**

<div class="compact">

**DB-LLM**: Dual binarization with flexible scaling
**Integration**: Replace ApiQ quantization with DB-LLM formulation  
**Result**: ❌ Increased overfitting, worse performance

</div>

## **Key Insights from Failed Attempts**

<div class="highlight">

1. **Representational capacity**: LoRA alone cannot replace full weight retraining
2. **Dataset dependency**: Large, diverse datasets crucial for QAT success
3. **Partial training limitations**: Cannot achieve full QAT representational power

</div>

---

# Proposed Solution: Saliency-Aware Regularization

## **Core Innovation**: Weight importance-based regularization

<div class="compact">

**Key insight**: Not all weights are equally important for model performance

</div>

<div class="formula">

$$\text{Regularization term} = \sum_{i=1}^{N} \alpha_i (w_i - Q(w_i))^2$$

</div>

<div class="compact">

Where:
- **w_i**: Individual weight parameters
- **Q(w_i)**: Quantized version of weight w_i
- **α_i**: Saliency score for parameter i

</div>

## **Saliency Calculation**

<div class="compact">

**Method**: Hessian approximation using squared gradients (following SqueezeLLM)
**Data**: Small calibration set (100 samples, sequence length 512)
**Source**: WikiText-2 or C4 dataset

</div>

## **Two Variants Tested**

<div class="compact">

1. **BeforeLoRA**: Penalty between original and quantized weights (before LoRA)
2. **AfterLoRA**: Penalty between original and final weights (after LoRA)

</div>

---

# Training Framework Overview

<div class="figure-note">

*Available visualizations: weight_computation.pdf and block_wise_training.pdf showing the complete training pipeline*

</div>

## **Enhanced ApiQ Training Process**

<div class="compact">

**Step 1**: Initialize quantization parameters and LoRA weights
**Step 2**: For each transformer block sequentially:
- Compute saliency scores α_i for all weights
- Optimize quantization parameters and LoRA weights
- Apply saliency-aware regularization term
- Use output of current block as input to next block

**Step 3**: Final model with preserved salient weights

</div>

## **Key Training Details**

<div class="compact">

- **Sequential block optimization**: Prevents error accumulation
- **Regularization integration**: Added to existing ApiQ loss function
- **Memory efficiency**: Minimal overhead compared to baseline ApiQ
- **Hyperparameter tuning**: Coefficient scaling per layer depth

</div>

<div class="highlight">

**Advantage**: Balances output preservation (ApiQ strength) with weight preservation (overfitting mitigation)

</div>

---

# Main Results: Performance Improvements

## **LLaMA-2-7B Results**

<div class="compact">

| Method | WikiText-2 PPL | C4 PPL | WinoGrande | HellaSwag | ArcC | ArcE | PIQA | Avg |
|--------|----------------|--------|------------|-----------|------|------|------|-----|
| **Full-Precision** | 5.47 | 6.97 | 69.22% | 57.16% | 43.52% | 76.26% | 78.07% | **64.85%** |
| **Original ApiQ** | 7.56 | 10.42 | 62.83% | 46.53% | 31.57% | 66.54% | 72.09% | **55.91%** |
| **APIQ (Ours)** | **7.54** | **10.18** | **64.09%** | **47.08%** | **32.08%** | **67.55%** | **72.63%** | **56.69%** |

</div>

## **LLaMA-2-13B Results**

<div class="compact">

| Method | WikiText-2 PPL | C4 PPL | Avg Accuracy |
|--------|----------------|--------|--------------|
| **Full-Precision** | 4.88 | 6.47 | **67.81%** |
| **Original ApiQ** | 6.46 | 8.93 | **60.91%** |
| **APIQ (Ours)** | **6.43** | **8.90** | **61.43%** |

</div>

<div class="highlight">

**Key Improvements**: +0.78% average accuracy (7B), +0.52% average accuracy (13B)
**Gap Recovery**: 10.85% of performance gap (7B), 7.54% of performance gap (13B)

</div>

---

# Conclusion

## **APIQ: Enhancing Ultra-Low-Bit Quantization**

<div class="highlight">

**Core Innovation**: Saliency-aware weight preservation regularization that mitigates overfitting in ultra-low-bit quantization while maintaining ApiQ's efficiency advantages

</div>

## **Key Achievements**

<div class="compact">

1. **Performance improvement**: Consistent gains across all benchmarks
2. **Overfitting mitigation**: Better generalization to unseen data
3. **Practical applicability**: Minimal computational overhead
4. **Methodological insights**: Understanding of QAT vs partial training trade-offs
5. **Generalizability**: Framework applicable to other quantization methods

</div>

## **Final Perspective**

**APIQ demonstrates that thoughtful regularization can significantly improve ultra-low-bit quantization, bridging the gap between efficiency and accuracy in resource-constrained LLM deployment** 