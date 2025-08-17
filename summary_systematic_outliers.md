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

# Systematic Outliers in Large Language Models

### Yongqi An, Xu Zhao, Tao Yu, Ming Tang, Jinqiao Wang
### Institute of Automation, Chinese Academy of Sciences

**ICLR 2025**

---

# The Outlier Problem in LLMs

## **Current Understanding vs. Reality**

<div class="two-columns">
<div>

### **Previous Focus:**
- ❌ **Algorithmic mitigation**: How to reduce outlier impact
- ❌ **Isolated treatment**: Treating outliers separately
- ❌ **Limited investigation**: No systematic analysis of causes
- ❌ **Compression challenges**: Outliers complicate quantization & pruning

</div>
<div>

### **What We Don't Know:**
- ❓ **Why do outliers occur?**
- ❓ **How do they influence model behavior?**
- ❓ **Are different types connected?**
- ❓ **What role do they actually play?**

</div>
</div>

<div class="highlight">

**Research Gap**: Existing work focuses on mitigation without understanding formation mechanisms and functional roles

</div>

---

# Systematic Outliers: Definition & Categorization

## **Three Types of Outliers in LLMs**

### **Formal Definitions:**

<div class="formula">

**Activation Outliers:**
$$\mathcal{O}_{\text{activation}} = \{(i, j) \mid |h_{i,j}| > \tau \cdot \mu_{h}\}$$
where $\mu_{h} = \frac{1}{B \cdot H} \sum_{i,j} |h_{i,j}|$

**Weight Outliers:**  
$$\mathcal{O}_{\text{weight}} = \{(i, j) \mid |w_{i,j}| > \tau \cdot \mu_{w_i}\}$$
where $\mu_{w_i} = \frac{1}{I} \sum_{j} |w_{i,j}|$

**Attention Outliers:**
$$\mathcal{O}_{\text{attention}} = \{j \mid \hat{A}_{j} > \tau \cdot \mu_{A}\}$$
where $\hat{A}_{j} = \sum_{i=1}^{L} A_{i,j}$

</div>

**Threshold**: $\tau = 1000$ (empirically set to isolate extreme deviations)

---

# Where Do Outliers Appear?

## **Systematic Locations Across LLM Components**

<div class="two-columns">
<div>

### **Activation Outliers:**
- **Layer outputs**: $\mathbf{h}_{\ell} \in \mathbb{R}^{B \times H}$
- **Down-projection inputs**: $\mathbf{x}_{\ell}^{\text{down}} \in \mathbb{R}^{B \times H}$

### **Weight Outliers:**
- **Down-projection matrices**: $\mathbf{W}_{\ell}^{\text{down}} \in \mathbb{R}^{O \times I}$
- **Concentrated in specific rows/columns**

</div>
<div>

### **Attention Outliers:**
- **Cumulative attention scores**: $\mathbf{A}^i_{\ell} \in \mathbb{R}^{L \times L}$
- **Specific attention heads show 20%-95% variation**

### **Key Patterns:**
- 🎯 **Token-level**: Initial tokens, weak semantic tokens (`.`, `_`)
- 📊 **Layer-wise**: Concentrated in shallow layers, persist through middle
- 🔍 **Feature-wise**: Confined to specific dimensions

</div>
</div>

---

# Formation Mechanism Hypothesis

## **Three Potential Roles of Systematic Outliers**

### **Hypothesis 1: Fixed but Important Biases**
- Act as stable values influencing model behavior
- Consistent emphasis on certain tokens/features
- **Problem**: Can't explain context variation

### **Hypothesis 2: Context-Aware Biases**  
- Dynamically adjust based on input sequence
- Adaptive signals guiding attention allocation
- **Problem**: Insufficient for outlier prevention

### **Hypothesis 3: Context-Aware Scaling Factors**
- Implicit scaling that reduces contextual impact
- Help minimize unnecessary updates for certain tokens
- **Evidence**: Value vectors of outlier tokens have smaller magnitudes

---

# Experimental Validation Framework

## **Five Attention Variants for Systematic Analysis**

<div class="compact">

| **Variant** | **Formulation** |
|-------------|-----------------|
| **(a) Default** | $\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right)V$ |
| **(b) Fixed Bias** | $\text{Attn}(Q, K, V; \mathbf{v}') = \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right)V + \mathbf{v}'$ |
| **(c) Context-Aware Bias** | $\text{Attn}(Q, K, V; \mathbf{k}', \mathbf{v}') = \text{softmax}\left(\frac{Q [K^T \ \mathbf{k}']^T}{\sqrt{d}}\right)\begin{bmatrix}V \\ \mathbf{v}'^T \end{bmatrix}$ |
| **(d) Attention Bias** | $\text{Attn}(Q, K, V; \mathbf{k}', \mathbf{v}') = \text{softmax}\left(\frac{Q [K^T \ \mathbf{k}']^T}{\sqrt{d}}\right) \begin{bmatrix}V \\ \mathbf{v}'^T \end{bmatrix}$ |
| **(e) Context-Aware Scaling** | $\text{Attn}(Q, K, V) = S_c(x) \cdot \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right)V$ |

</div>

**Training Setup**: 5 GPT-2 models, 50K iterations, ~2B tokens each

---

# Experimental Results: Key Findings

## **Only Scaling Factors Prevent Systematic Outliers**

<div class="two-columns">
<div>

### **Outlier Formation Results:**
- ❌ **Fixed bias (b)**: Outliers persist
- ❌ **Context-aware bias (c)**: Outliers persist  
- ✅ **Attention bias (d)**: Outliers eliminated
- ✅ **Context-aware scaling (e)**: Outliers eliminated

### **Critical Insight:**
**Scaling factor is the key mechanism** that prevents systematic outlier formation

</div>
<div>

### **Evidence from Experiments:**
- **Variants (d) & (e)** both include scaling factors
- **Comparison (c) vs (d)** confirms scaling factor importance
- **Fixed/context-aware bias alone insufficient**

### **Validation:**
- Systematic outliers act as **implicit context-aware scaling factors**
- They emerge when explicit scaling is absent
- They serve to dynamically adjust attention impact

</div>
</div>

---

# Root Cause: Softmax Attention Mechanism

## **Mathematical Analysis of Outlier Formation**

### **1. Zero-Update Necessity**
Certain tokens (initial, weak semantic) require minimal updates:

<div class="formula">

$$\Delta x = \text{MHA}(Q_x, K, V) \approx 0$$

</div>

### **2. Softmax Dynamic Range Expansion**
To achieve zero-update, softmax must concentrate attention:

<div class="formula">

$$A_{xj^*} = \frac{\exp(M)}{\exp(M) + (n-1)} \approx 1 \text{ as } M \to \infty$$

$$\text{Requires: } \frac{Q_x K_{j^*}^T}{\sqrt{d_k}} \gg \frac{Q_x K_k^T}{\sqrt{d_k}}, \forall k \neq j^*$$

</div>

**Problem**: Extreme dynamic range needed → Large gradients → Outlier formation

---

# Propagation Through Network Layers

## **How Outliers Spread Across Components**

### **Multi-Head Attention (MHA) Impact:**

<div class="formula">

$$Q = \text{LN}(h_\ell) W_Q, \quad K = \text{LN}(h_\ell) W_K, \quad V = \text{LN}(h_\ell) W_V$$

$$\text{MHA}(x) = \sum_{j=1}^n A_{xj} V_j$$

</div>

**Result**: Concentrated attention → Steep gradients in $W_K, W_V$

### **MLP Amplification:**

<div class="formula">

$$z_{\text{down}} = W_{\text{down}} \sigma(W_{\text{up}} \text{LN}(h_{\ell+1/2}))$$

</div>

**Result**: Non-linear activation amplifies extreme MHA outputs

---

# Localization Patterns

## **Where Outliers Concentrate**

<div class="two-columns">
<div>

### **Token-Level Localization:**
- **Initial tokens**: Aggregate global information
- **Weak semantic tokens**: `.`, `-`, punctuation
- **Why**: These tokens need minimal contextual updates

### **Mathematical Insight:**
For zero-update tokens, softmax requires:

<div class="formula">

$$\sum_{j=1}^n A_{xj} V_j \approx 0$$

</div>

</div>
<div>

### **Channel-Level Localization:**
- **Fixed dimensions**: Specific rows/columns in weight matrices
- **Sparse concentration**: Few channels affected
- **Robustness preservation**: Most dimensions remain stable

### **Strategic Containment:**
- Model minimizes outlier spread
- Preserves overall representation stability
- Concentrates extreme values efficiently

</div>
</div>

---

# Supporting Evidence: Sigmoid Attention

## **Alternative Attention Mechanisms Confirm Analysis**

### **Sigmoid Attention Formulation:**

<div class="formula">

$$\text{SigmoidAttn}(\mathbf{X}) = \sigma\left(\frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_{qk}}}\right) \mathbf{V}$$

$$\text{where } \sigma(u) = \text{sigmoid}(u+b) = \frac{1}{1+e^{-(u+b)}}$$

</div>

### **Key Differences from Softmax:**
- **Independent outputs**: Values between 0 and 1 for each token
- **Allows true zeros**: Some outputs can approach zero
- **No normalization constraint**: No requirement to sum to 1

### **Result:**
✅ **Sigmoid attention completely eliminates systematic outliers**

**Conclusion**: Confirms softmax normalization as primary cause

---

# Practical Applications & Benefits

## **Model Compression & Training Improvements**

<div class="two-columns">
<div>

### **Compression Performance:**

| Method | PPL (FP16) | PPL (8-bit) | PPL (50% Sparse) |
|--------|------------|-------------|------------------|
| GPT-2 Default | 27.24 | 93.44 | 7235.68 |
| + Context-Aware Scaling | 26.95 | **29.22** | **39.47** |

### **Key Improvements:**
- **Quantization**: 93.44 → 29.22 PPL
- **Pruning**: 7235.68 → 39.47 PPL
- **Overhead**: <0.1% parameter increase

</div>
<div>

### **Training Benefits:**
- ⚡ **Faster convergence**: Smoother optimization landscape
- 📈 **Better stability**: Reduced gradient extremes
- 🎯 **Maintained performance**: No degradation in final metrics

### **Why It Works:**
- **Explicit scaling** replaces implicit outlier mechanism
- **Dynamic adjustment** without extreme values
- **Hardware friendly**: Compatible with existing systems

</div>
</div>

---

# Technical Implementation Details

## **Context-Aware Scaling Factor Mechanism**

### **Implementation in Practice:**

<div class="formula">

$$\text{Attn}(Q, K, V) = S_c(x) \cdot \text{softmax}\left(\frac{Q K^T}{\sqrt{d}}\right)V$$

</div>

**Where**:
- $S_c(x)$: Learnable scaling factor dependent on input context
- **Initialization**: $\mathcal{N}(0, 0.02\mathbf{I})$ for stability
- **Training**: Standard backpropagation with minimal overhead

### **Parameter Efficiency:**
- **GPT-2**: 123.59M → 123.70M parameters (+0.09%)
- **Negligible memory cost**: Practical for large-scale deployment
- **Drop-in replacement**: Compatible with existing architectures

---

# Theoretical Contributions Summary

## **Key Insights & Mechanisms**

<div class="highlight">

**Core Discovery**: Systematic outliers are implicit context-aware scaling factors that emerge from softmax attention's dynamic range requirements

</div>

### **Formation Mechanism:**
1. **Zero-update necessity** for certain tokens
2. **Softmax dynamic range expansion** to achieve concentration  
3. **Gradient amplification** through network layers
4. **Localization** at specific tokens and channels

### **Functional Role:**
- **Implicit scaling factors** that reduce unnecessary contextual updates
- **Dynamic adaptation** based on input sequence context
- **Stability preservation** through sparse concentration

### **Solution Strategy:**
- **Explicit context-aware scaling** eliminates need for implicit outliers
- **Maintains functionality** while improving robustness
- **Enables better compression** and training stability

---

# Broader Impact & Future Directions

## **Research & Practical Implications**

<div class="two-columns">
<div>

### **Scientific Understanding:**
- 🔬 **Mechanistic insight**: Why outliers form in Transformers
- 🎯 **Universal phenomenon**: Observed across model families
- 📊 **Systematic analysis**: Rigorous categorization framework
- 🔄 **Attention mechanism**: Fundamental understanding of softmax impact

### **Model Design:**
- 🏗️ **Architecture improvements**: Better attention mechanisms
- ⚡ **Training optimization**: Faster, more stable convergence
- 🎛️ **Parameter efficiency**: Minimal overhead solutions

</div>
<div>

### **Practical Applications:**
- 📱 **Edge deployment**: Better compression for mobile/edge
- 🏭 **Production systems**: More robust quantization
- 💾 **Memory efficiency**: Improved KV cache compression
- ⚡ **Inference speed**: Hardware-friendly implementations

### **Future Research:**
- 🔄 **Alternative attention**: Beyond softmax mechanisms
- 🎯 **Architecture design**: Outlier-aware model design
- 📊 **Systematic studies**: Other emergent phenomena
- 🔬 **Theoretical framework**: Deeper mathematical analysis

</div>
</div>

---

# Conclusion

## **Systematic Outliers: From Mystery to Mechanism**

<div class="highlight">

**This work transforms understanding of outliers from algorithmic nuisance to fundamental emergent mechanism in Transformer architectures**

</div>

### **Key Achievements:**
- 🎯 **Systematic categorization**: Three types of interconnected outliers
- 🔬 **Root cause identification**: Softmax attention as primary driver  
- 📊 **Functional role clarification**: Implicit context-aware scaling factors
- ⚡ **Practical solution**: Explicit scaling with <0.1% overhead

### **Impact:**
- **Theoretical**: Deep understanding of Transformer mechanisms
- **Practical**: Better model compression and training efficiency
- **Future**: Foundation for next-generation architecture design

**Code Available**: https://github.com/an-yongqi/systematic-outliers 