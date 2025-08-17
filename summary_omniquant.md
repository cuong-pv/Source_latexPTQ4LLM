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

# OmniQuant: Omnidirectionally Calibrated Quantization
## for Large Language Models

### Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, et al.
### OpenGVLab, Shanghai AI Laboratory | The University of Hong Kong

**ICLR 2024**

---

# The Challenge: Low-bit Quantization

## **Current PTQ Performance Gaps**

<div class="two-columns">
<div>

### **Existing Methods Struggle:**
- ❌ **W4A4**: Dramatic performance drops
- ❌ **W2A16**: Near-collapse performance  
- ❌ **Hand-crafted parameters**: Suboptimal solutions
- ❌ **Limited to W8A8**: Can't push boundaries

</div>
<div>

### **QAT vs PTQ Trade-off:**
- ✅ **QAT**: Better accuracy
- ❌ **QAT**: 100k samples + hundreds GPU hours
- ✅ **PTQ**: 128 samples + 1-16 hours
- ❌ **PTQ**: Poor low-bit performance

</div>
</div>

<div class="highlight">

**Key Question**: Can we achieve QAT performance with PTQ efficiency?

</div>

---

# OmniQuant Solution Overview

## **Core Innovation: Learnable Quantization Parameters**

<div class="two-columns">
<div>

### **Learnable Weight Clipping (LWC)**
- 🎯 **Target**: Weight quantization difficulty
- 🔧 **Method**: Optimize clipping thresholds
- 📊 **Benefit**: Better weight distributions

### **Learnable Equivalent Transformation (LET)**
- 🎯 **Target**: Activation outlier issues
- 🔧 **Method**: Channel-wise scaling & shifting
- 📊 **Benefit**: Shift difficulty to weights

</div>
<div>

### **Block-wise Optimization**
- 🏗️ **Framework**: Sequential block processing
- ⚡ **Efficiency**: Memory-friendly optimization
- 🎛️ **Parameters**: Frozen weights + learnable params

### **Universal Compatibility**
- 🔄 **Weight-only**: W4A16, W3A16, W2A16
- 🔄 **Weight-activation**: W6A6, W4A4
- 🚀 **No runtime cost**: Parameters absorbed

</div>
</div>

---

# Problem Formulation

## **Block-wise Quantization Error Minimization**

<div class="formula">

$$\arg \min_{\Theta_1, \Theta_2} \left\lVert \mathcal{F}(\mathbf{W},\mathbf{X}) - \mathcal{F}\big(Q_w(\mathbf{W}; \Theta_1,\Theta_2),Q_a(\mathbf{X}, \Theta_2)\big) \right\rVert$$

</div>

**Where:**
- **$\mathcal{F}$**: Transformer block mapping function
- **$\mathbf{W}, \mathbf{X}$**: Full-precision weights and activations  
- **$Q_w(\cdot), Q_a(\cdot)$**: Weight and activation quantizers
- **$\Theta_1$**: LWC parameters (clipping strengths)
- **$\Theta_2$**: LET parameters (scaling & shifting)

---

# Learnable Weight Clipping (LWC)


### **Standard MinMax Limitation:**
Treats all weights equally → Poor outlier handling

### **LWC Formulation:**

<div class="formula">

$$\mathbf{W_q} = \text{clamp}\left(\left\lfloor \frac{\mathbf{W}}{h} \right\rceil + z, 0, 2^{N}-1\right)$$

**Where:**
$$h = \frac{\gamma\max(\mathbf{W})-\beta\min(\mathbf{W})}{2^{N}-1}, \quad z = -\left\lfloor \frac{\beta\min(\mathbf{W})}{h} \right\rceil$$

</div>

### **Key Parameters:**
- **$\gamma, \beta \in [0,1]$**: Learnable clipping strengths via sigmoid
- **Upper bound**: $\gamma \max(\mathbf{W})$
- **Lower bound**: $\beta \min(\mathbf{W})$  
- **Initialization**: $\gamma = \beta = \text{sigmoid}(4) \approx 0.98$

---

# Learnable Equivalent Transformation (LET)

## **Channel-wise Activation Management**

### **Linear Layer Transformation:**

<div class="formula">

$$\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{B} = [\underbrace{(\mathbf{X}-\delta)\oslash s}_{\tilde{\mathbf{X}}}]\cdot[\underbrace{s\odot \mathbf{W}}_{\tilde{\mathbf{W}}}] + [\underbrace{\mathbf{B} + \delta\mathbf{W}}_{\tilde{\mathbf{B}}}]$$

</div>

**Parameters:**
- **$s \in \mathbb{R}^{1\times C_{in}}$**: Channel-wise scaling factors
- **$\delta \in \mathbb{R}^{1\times C_{in}}$**: Channel-wise shifting factors
- **$\oslash, \odot$**: Element-wise division and multiplication

### **Quantized Implementation:**

<div class="formula">

$$\mathbf{Y} = Q_a(\tilde{\mathbf{X}}) Q_w(\tilde{\mathbf{W}}) + \widetilde{\mathbf{B}}$$

</div>

---

# Attention Mechanism Enhancement

## **Extending LET to Self-Attention**

### **Query-Key Transformation:**

<div class="formula">

$$\mathbf{P} = \text{Softmax}(\mathbf{Q} \mathbf{K}^T) = \text{Softmax}\left((\underbrace{\mathbf{Q}\oslash s_a}_{\tilde{\mathbf{Q}}}) (\underbrace{s_a\odot\mathbf{K}^T}_{\tilde{\mathbf{K}}^T})\right)$$

</div>

### **Quantized Attention:**

<div class="formula">

$$\mathbf{P} = \text{Softmax}\left(Q_a(\tilde{\mathbf{Q}}) Q_a(\tilde{\mathbf{K}}^T)\right)$$

</div>

**Key Benefits:**
- **KV Cache Quantization**: Reduces memory for long sequences  
- **Parameter Absorption**: $s_a$ factors fused into projection weights
- **No Runtime Cost**: Equivalent transformation maintained

---

# Training Strategy & Implementation

## **Efficient Block-wise Optimization**

<div class="two-columns">
<div>

### **Training Configuration:**
- **Optimizer**: AdamW (zero weight decay)
- **Learning Rates**: 
  - LWC: $5 \times 10^{-3}$
  - LET: $1 \times 10^{-2}$
- **Epochs**: 20 (40 for W2A16)
- **Batch Size**: 1

</div>
<div>

### **Data & Hardware:**
- **Calibration**: 128 samples (2048 tokens)
- **Dataset**: WikiText2 random segments
- **Hardware**: Single A100-40G GPU
- **Time**: 1-16 hours (LLaMA-2 7B-70B)

</div>
</div>

### **Parameter Initialization:**
- **Scaling factors**: SmoothQuant initialization
- **Shifting factors**: Outlier Suppression+ initialization  
- **Clipping strengths**: $\gamma = \beta = \text{sigmoid}(4)$

---

# Experimental Results: Weight-Only Quantization

## **LLaMA Family Performance (WikiText2 Perplexity)**

| Model | FP16 | W2A16 (GPTQ) | W2A16 (Ours) | W3A16 (AWQ) | W3A16 (Ours) |
|-------|------|--------------|--------------|-------------|--------------|
| LLaMA-7B | 5.68 | 2.1e3 | **15.47** | 11.88 | **6.49** |
| LLaMA-13B | 5.09 | 5.5e3 | **13.21** | 7.45 | **5.68** |
| LLaMA-65B | 3.53 | 55.91 | **7.58** | 5.21 | **4.04** |
| LLaMA2-70B | 3.31 | 77.95 | **7.81** | - | **3.92** |

<div class="highlight">

**Dramatic Improvements**: 348% better than SqueezeLLM at 2-bit, 10.4% better than QTIP at 2-bit vector quantization

</div>

---

# Experimental Results: Weight-Activation Quantization

## **Zero-shot Task Performance (LLaMA Models)**

<div class="compact">

| Model | Method | PIQA | ARC-e | ARC-c | BoolQ | HellaSwag | Winogrande | **Avg** |
|-------|--------|------|-------|-------|-------|-----------|------------|---------|
| **LLaMA-7B** | FP16 | 77.47 | 52.48 | 41.46 | 73.08 | 73.00 | 67.07 | 64.09 |
| | SmoothQuant W4A4 | 49.80 | 30.40 | 25.80 | 49.10 | 27.40 | 48.00 | 38.41 |
| | LLM-QAT W4A4 | 51.50 | 27.90 | 23.90 | 61.30 | 31.10 | 51.90 | 41.27 |
| | **OmniQuant W4A4** | **66.15** | **45.20** | **31.14** | **63.51** | **56.44** | **53.43** | **52.65** |

</div>

<div class="highlight">

**Key Achievement**: +6.22% improvement over LLM-QAT, demonstrating superior performance to recent QAT methods

</div>

---

# Technical Innovations Summary

## **Core Contributions**

<div class="two-columns">
<div>

### **Learnable Weight Clipping:**
- 🎯 **Novel clipping strategy** via strength parameters
- 📈 **Reduces optimization difficulty** vs. direct threshold learning  
- 🔄 **Backward compatible** with MinMax quantization
- 📊 **Significant improvements** in extreme quantization

</div>
<div>

### **Learnable Equivalent Transformation:**
- 🔄 **Differentiable optimization** vs. hand-crafted parameters
- 🎯 **Attention mechanism support** for KV cache quantization
- ⚡ **Zero runtime cost** through parameter fusion
- 🌐 **Universal framework** for weight-only & weight-activation

</div>
</div>

### **Block-wise Framework Benefits:**
- 💾 **Memory efficient**: Sequential block processing
- ⚡ **Fast convergence**: Limited parameter space  
- 🔧 **Easy optimization**: Simple SGD algorithm
- 🏗️ **Scalable**: Single GPU for 70B models

---

# Deployment & Practical Impact

## **Real-world Benefits**

<div class="two-columns">
<div>

### **Memory Reduction:**
- **W4A16g128**: ~75% memory savings
- **W2A16g128**: ~87% memory savings  
- **Falcon-180B**: 335GB → 65GB (single A100)

### **Inference Speedup:**
- **W4A16**: ~2× speedup vs FP16
- **W2A16**: ~3× speedup potential
- **Hardware friendly**: Compatible with existing kernels

</div>
<div>

### **Broad Compatibility:**
- ✅ **Models**: OPT, LLaMA, LLaMA-2, Falcon-180B
- ✅ **Instructions**: LLaMA-2-Chat generalization
- ✅ **Kernels**: Drop-in replacement for existing quantization
- ✅ **Precision**: 2-bit to 8-bit support

### **Parameter Efficiency:**
- 🔥 **Zero inference cost**: All parameters absorbed
- 📦 **Minimal training overhead**: Few learnable params
- ⚡ **PTQ efficiency**: Hours vs days for QAT

</div>
</div>

---

# Future Directions & Conclusion

## **Key Takeaways**

<div class="highlight">

**OmniQuant bridges the QAT-PTQ performance gap through learnable quantization parameters while maintaining PTQ efficiency**

</div>

### **Technical Achievements:**
- 🎯 **Universal quantization**: Weight-only + weight-activation support
- 📈 **State-of-the-art results**: Especially in extreme low-bit settings  
- ⚡ **Practical efficiency**: Single GPU, hours not days
- 🔄 **Zero deployment cost**: Parameter-free inference

### **Impact & Future Work:**
- 🌐 **Democratizes deployment**: Large models on single GPU
- 🔬 **Research directions**: Extension to other architectures
- 🏭 **Industry adoption**: Production-ready quantization framework
- 📱 **Edge deployment**: Enables mobile/edge LLM inference 