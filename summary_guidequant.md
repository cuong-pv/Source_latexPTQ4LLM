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

# GuidedQuant: LLM Quantization
## via Exploiting End Loss Guidance

### Jinuk Kim, Marwa El Halabi, Wonpyo Park, Clemens JS Schaefer, Deokjae Lee, Yeonhong Park, Jae W. Lee, Hyun Oh Song

**ICML 2025** | **Seoul National University, Samsung AI Lab, Google**

---

# Motivation: PTQ Limitations

## **Current State of Post-Training Quantization**
- **Layer-wise reconstruction**: Treats all features equally
  - ❌ **Ignores** varying impact on end loss
  - ❌ **Minimizes**: `||XŴ - XW||²_F` without feature importance

- **Weight-based methods**: Use end loss but miss dependencies
  - ❌ **Diagonal Fisher** approximation only
  - ❌ **No cross-weight** interactions within channels

## **The Gap**

<div class="highlight">

**No existing method combines end-loss guidance AND preserves weight dependencies at scale**

</div>

---

# Problem Formulation

## **Traditional Layer-wise Objective**
Current PTQ methods minimize reconstruction error:

<div class="formula">

$$\min_{\hat{W}} \|X^{(l)} W^{(l)} - X^{(l)} \hat{W}^{(l)}\|_F^2 = \sum_{i,j} (Z_{ij}^{(l)} - \hat{Z}_{ij}^{(l)})^2$$

</div>

## **Weighted K-means Approach (SqueezeLLM)**
Uses diagonal Fisher approximation:

<div class="formula">

$$\min_{\hat{w}} (\hat{w} - w)^T \text{diag}(F) (\hat{w} - w) = \sum_k F_{kk} (\hat{w}_k - w_k)^2$$

</div>

**Problem**: Ignores off-diagonal Fisher terms → misses weight interactions

---

# GuidedQuant: Core Innovation

## **Gradient-Weighted Layer Reconstruction**

<div class="formula">

$$\left\| \frac{\partial \ell}{\partial Z^{(l)}} \odot (X^{(l)} W^{(l)} - X^{(l)} \hat{W}^{(l)}) \right\|_F^2 = \sum_{i,j} \left(\frac{\partial \ell}{\partial Z_{ij}^{(l)}} (Z_{ij}^{(l)} - \hat{Z}_{ij}^{(l)})\right)^2$$

</div>

## **Key Innovation**
**Theoretical Foundation**: Equivalent to block-diagonal Fisher approximation

<div class="formula">

$$\sum_{j=1}^{d_{\text{out}}^{(l)}} (w_j^{(l)} - \hat{w}_j^{(l)})^T F_j^{(l)} (w_j^{(l)} - \hat{w}_j^{(l)})$$

</div>

Where $F_j^{(l)} = \frac{1}{n} \sum_{i=1}^n \left(\frac{\partial \ell_i}{\partial w_j^{(l)}}\right)\left(\frac{\partial \ell_i}{\partial w_j^{(l)}}\right)^T$

---

# GuidedQuant: Method Overview

## **Three-Step Process**

### **Step 1: Gradient Computation**
- Forward pass on calibration data
- Backward pass to compute $\frac{\partial \ell}{\partial Z^{(l)}}$ for each layer

### **Step 2: Practical Approximation**
- **Challenge**: Full Fisher matrix = 110TB for Llama-2-7B
- **Solution**: Group output channels, average Fisher blocks within groups
- **Storage**: Reduces to manageable size with group size `g=4`

### **Step 3: Universal Application**
- **Plug-in compatibility** with any layer-wise output-based PTQ method
- Works across quantization types: scalar, vector, weight-and-activation

---

# Efficient Implementation

## **Scalability Solution**

### **Storage Reduction**
Instead of storing full $d_{\text{in}} \times d_{\text{in}}$ Fisher blocks:

<div class="formula">

$$\hat{F}_g^{(l)} = \frac{1}{|G_g|} \sum_{j \in G_g} F_j^{(l)}$$

</div>

Where $G_g$ is the g-th group of output channels.

### **Computational Benefits**
- **Memory**: 110TB → Practical (with grouping)
- **Time**: One forward + backward pass overhead
- **Compatibility**: Zero architectural changes required

<div class="highlight">

**18× memory reduction while preserving most Fisher structure information**

</div>

---

# Novel Algorithm: LNQ

## **Layer-wise Non-uniform Quantization**

### **Problem**: GPTVQ 1D uses suboptimal algorithm

### **LNQ Solution**: Alternating Minimization
1. **Codebook optimization**: Closed-form solution
2. **Assignment optimization**: Coordinate descent
3. **Convergence**: Guaranteed monotonic decrease

<div class="formula">

$$\min_{\mathcal{C}, \mathcal{A}} \sum_{i,j} \left(\frac{\partial \ell}{\partial Z_{ij}} (Z_{ij} - \mathcal{C}_{\mathcal{A}_{ij}})\right)^2$$

</div>

**Performance**: Outperforms GPTVQ 1D and matches SqueezeLLM

---

# Experimental Setup

## **Comprehensive Evaluation**

<div class="two-columns">

### **Models Tested**
- **Llama-2**: 7B, 13B, 70B
- **Llama-3**: 8B
- **Primary results**: Llama-2-7B

### **Quantization Types**
- **Weight-only Scalar**: 2-bit non-uniform
- **Weight-only Vector**: 2-bit vector quantization
- **Weight-and-Activation**: W4A4KV4

</div>

### **Evaluation Metrics**
- **Perplexity**: WikiText2 (4K/2K context), C4
- **Zero-shot**: Common sense reasoning tasks
- **Baselines**: SqueezeLLM, QTIP, SpinQuant, GPTQ, AWQ

---

# Main Results: Dramatic Improvements

## **Summary of Performance Gains**

| Type | Method | Bits | WikiText2 PPL | Improvement |
|------|--------|------|---------------|-------------|
| **Original** | Full Precision | 16 | 5.12 | - |
| **Weight-only Scalar** | SqueezeLLM | 2.01 | 39.58 | - |
| | LNQ (Ours) | 2.01 | 23.31 | 41% |
| | **LNQ + GuidedQuant** | 2.01 | **8.83** | **🔥 348%** |
| **Weight-only Vector** | QTIP | 2.00 | 6.82 | - |
| | **QTIP + GuidedQuant** | 2.00 | **6.11** | **10.4%** |
| **Weight-and-Activation** | SpinQuant | W4A4KV4 | 5.95 | - |
| | **SpinQuant + GuidedQuant** | W4A4KV4 | **5.89** | **1.0%** |

---

# Results Analysis: Why GuidedQuant Works

## **Breakdown by Quantization Type**

<div class="compact">

### **2-bit Scalar: Game-Changing Results**
- **348% improvement** over SqueezeLLM (39.58 → 8.83 PPL)
- **62% improvement** over base LNQ algorithm
- Makes 2-bit quantization practically viable

### **2-bit Vector: Consistent Gains**
- **10.4% improvement** over state-of-the-art QTIP
- Maintains computational efficiency
- Demonstrates universality across quantization schemes

### **4-bit Weight-and-Activation: Steady Progress**
- **1% improvement** over SpinQuant
- Smaller gains due to activation quantization constraints
- Still consistent with theoretical expectations

</div>

**Key Insight**: Larger improvements at lower bit-widths where gradient guidance is most critical

---

# Fisher Matrix: Why Block-Diagonal Works

<div class="compact">

## **Empirical Evidence for Channel Structure**

### **Visualization Results (Llama-2-7B)**
- **Strong block-diagonal structure** in Fisher matrix
- **Channel blocks**: Size $d_{\text{in}} \times d_{\text{in}}$ 
- **Within-channel dependencies** much stronger than cross-channel

### **Approximation Comparison**

<div class="two-columns">

### **Diagonal (SqueezeLLM)**
- ❌ Misses ALL off-diagonal terms
- ❌ Ignores weight interactions

### **GuidedQuant**
- ✅ Captures channel block structure
- ✅ Preserves critical dependencies
- ✅ Manageable storage with grouping

</div>

<div class="highlight">

**Block-diagonal approximation captures 90%+ of Fisher information while reducing storage by 18×**

</div>

---

# Implementation Details
<div class="compact">
## **Practical Considerations**

### **Group Size Trade-offs**
- **Smaller g**: Better Fisher approximation, higher storage
- **Larger g**: Lower storage, some approximation loss
- **Optimal**: g=4 for most applications

### **Computational Cost**
- **Gradient computation**: One forward + backward pass
- **Fisher computation**: Efficient with grouping
- **Integration**: Minimal overhead over base methods

### **Compatibility Matrix**

| PTQ Method | Scalar | Vector | W+A | Compatible |
|------------|--------|--------|-----|------------|
| GPTQ | ✅ | ❌ | ❌ | No (not layer-wise) |
| QTIP | ❌ | ✅ | ❌ | Yes |
| SpinQuant | ❌ | ❌ | ✅ | Yes |
| **GuidedQuant** | ✅ | ✅ | ✅ | Universal |


---

# Technical Contributions

## **Four Major Innovations**

<div class="compact">

### **1. Novel Objective Function**
- First end-loss guided layer-wise quantization for LLMs
- Theoretically grounded block-diagonal Fisher approximation

### **2. Scalable Implementation** 
- Efficient grouping strategy for modern LLM scales
- 110TB → practical storage requirements

### **3. Universal Plug-in Compatibility**
- Works with any layer-wise output-based PTQ method
- Supports all quantization types (scalar, vector, W+A)

### **4. Optimal LNQ Algorithm**
- First optimal algorithm for non-uniform scalar quantization
- Guaranteed monotonic convergence property

</div>

---

# Broader Impact & Future Work

## **Practical Impact**

### **Immediate Benefits**
- **Dramatic improvements** for challenging 2-bit quantization
- **Edge deployment** enablement for large models
- **Infrastructure compatibility** with existing systems

### **Limitations**
- Still approximates cross-layer interactions
- Additional gradient computation overhead
- Diminishing returns at higher bit-widths

## **Future Directions**

### **Algorithmic Extensions**
- Cross-layer dependency modeling
- Adaptive grouping strategies
- Hardware-specific optimizations

### **Application Domains**
- Vision transformers and multimodal models
- Integration with quantization-aware training

---

# Conclusion

## **GuidedQuant: A New Paradigm**

<div class="highlight">

**GuidedQuant is the first method to:**
- ✅ Combine end-loss guidance with weight dependency preservation
- ✅ Scale to 70B+ parameter models efficiently  
- ✅ Provide universal compatibility across quantization types
- ✅ Achieve dramatic improvements in challenging scenarios
- ✅ Offer plug-in integration with existing methods

</div>

### **Impact Summary**
- **Theoretical**: Block-diagonal Fisher approximation insight
- **Practical**: Production-ready improvements for any PTQ method
- **Future**: Foundation for next-generation loss-aware quantization

### **Bottom Line**
Transform any layer-wise PTQ method with principled end-loss guidance

---

# Questions & Discussion

## Thank you for your attention!

### **Key Takeaways**
1. **Problem**: PTQ methods ignore feature importance and weight dependencies
2. **Solution**: GuidedQuant uses gradient-weighted reconstruction optimally
3. **Result**: Universal improvements with dramatic gains at low bit-widths

### **Resources**
- **Paper**: "GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance" (ICML 2025)
- **Code**: https://github.com/snu-mllab/GuidedQuant
- **Contact**: hyunoh@snu.ac.kr

### **Discussion Topics**
- Extension to vision transformers and multimodal models
- Integration with quantization-aware training
- Hardware acceleration opportunities
