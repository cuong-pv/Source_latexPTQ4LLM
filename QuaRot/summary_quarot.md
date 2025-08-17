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
    gap: 1em;
  }
  .formula {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    padding: 0.8em;
    border-radius: 8px;
    margin: 1em 0;
    text-align: center;
    font-family: 'Times New Roman', serif;
  }
  .highlight {
    background: linear-gradient(120deg, #a7f3d0 0%, #a7f3d0 100%);
    background-repeat: no-repeat;
    background-size: 100% 0.3em;
    background-position: 0 88%;
    font-weight: bold;
  }
  .small-text {
    font-size: 0.9em;
  }
  .center {
    text-align: center;
  }
  .red {
    color: #dc2626;
  }
  .blue {
    color: #2563eb;
  }
  .green {
    color: #059669;
  }
---

# 🥕 QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs

**ETH Zurich, EPFL, Microsoft Research, IST Austria, NeuralMagic**

*Quantization scheme based on rotations for end-to-end 4-bit LLM inference*

---

# 🎯 Motivation: The Outlier Problem

## LLM Quantization Challenges
- **Memory & Compute**: LLMs require significant resources during prefill phase
- **Activation Outliers**: Large magnitude elements make quantization difficult
- **Mixed Precision**: Previous methods keep outliers in higher precision

## The Core Issue
<div class="two-columns">

**Traditional Approach (❌)**
- Identify outlier features with calibration
- Keep outliers in FP16/higher precision
- Complex mixed-precision implementations

**QuaRot Insight (✅)**
- **Eliminate outliers entirely through rotation**
- Apply computational invariance
- Enable uniform 4-bit quantization

</div>

<div class="highlight">Key Goal: Outlier-free 4-bit inference for all weights, activations, and KV cache</div>

---

# 🔍 Problem: Activation Outliers Everywhere

## Outlier Distribution Analysis

<div class="center">

**Before QuaRot**: Large outliers in activation distribution  
**After QuaRot**: Smooth, outlier-free distribution

</div>

## Why Outliers Are Problematic
- **Quantization Error**: Outliers dominate quantization range
- **Mixed Precision**: Hardware-inefficient implementations
- **Memory Overhead**: Additional storage for outlier indices
- **Performance Impact**: Complex kernels for different precisions

<div class="formula">
**Challenge**: How to remove outliers without changing model output?
</div>

---

# 💡 Core Innovation: Computational Invariance

## Mathematical Foundation

**Theorem 1 (RMSNorm Rotation Invariance):**<div class="formula">
For orthogonal matrix $\mathbf{Q} \in \mathbb{R}^{d \times d}$ with $\mathbf{Q}\mathbf{Q}^T = \mathbf{I}$:
$$\text{RMSNorm}(\mathbf{X}) = \text{RMSNorm}(\mathbf{X}\mathbf{Q}^T)\mathbf{Q}$$
</div>

**Proof:** <div class="formula">
$$\text{RMSNorm}(\mathbf{X}\mathbf{Q}^T) = \frac{\mathbf{X}\mathbf{Q}^T}{\sqrt{\text{mean}((\mathbf{X}\mathbf{Q}^T)^2)}} = \frac{\mathbf{X}\mathbf{Q}^T}{\sqrt{\text{mean}(\mathbf{X}^2)}} = \text{RMSNorm}(\mathbf{X})\mathbf{Q}^T$$
</div>

---

## Weight Transformation Strategy

**Linear Layer Equivalence:**<div class="formula">
$$\mathbf{Y} = \text{RMSNorm}(\mathbf{X}) \mathbf{W} = \text{RMSNorm}(\mathbf{X}\mathbf{Q}^T) \mathbf{Q} \mathbf{W}$$
$$\text{Define: } \mathbf{W}' = \mathbf{Q}\mathbf{W}, \text{ then } \mathbf{Y} = \text{RMSNorm}(\mathbf{X}') \mathbf{W}'$$
</div>

**Attention Block Transformation:**<div class="formula">
$$\mathbf{W}_k \leftarrow \mathbf{Q}^T \text{diag}(\boldsymbol\alpha) \mathbf{W}_k, \quad \mathbf{W}_{\text{out}} \leftarrow \mathbf{W}_{\text{out}} \mathbf{Q}$$
</div>

Where $\text{diag}(\boldsymbol\alpha)$ absorbs RMSNorm scaling factors.

<div class="highlight">Key Insight: Orthogonal rotations preserve computation while eliminating outliers through energy redistribution</div>

---

# 🛠️ Method: Detailed Two-Stage Transformation

## Stage 1: Model Rotation (Full Precision)

### 1a. RMSNorm Fusion and Weight Modification

**RMSNorm Parameter Absorption:**<div class="formula">
$$\text{Given: } \mathbf{Y} = \text{RMSNorm}(\mathbf{X}) \mathbf{W} = \frac{\mathbf{X}}{\text{rms}(\mathbf{X})} \text{diag}(\boldsymbol\gamma) \mathbf{W}$$
$$\text{Fuse: } \mathbf{W}' = \text{diag}(\boldsymbol\gamma) \mathbf{W}$$
</div>

**Randomized Hadamard Application:**<div class="formula">
$$\mathbf{Q} = \mathbf{D}_1 \mathbf{H} \mathbf{D}_2 \mathbf{H} \mathbf{D}_3$$
$$\text{where } \mathbf{D}_i = \text{diag}(\pm 1), \mathbf{H} = \text{Hadamard matrix}$$
</div>

---

**Input/Output Weight Transformation:**<div class="formula">
$$\mathbf{W}_{\text{in}} \leftarrow \mathbf{Q}^T \mathbf{W}_{\text{in}}, \quad \mathbf{W}_{\text{out}} \leftarrow \mathbf{W}_{\text{out}} \mathbf{Q}$$
</div>

### 1b. FFN Activation Rotation

**Down-Projection Input Rotation:**<div class="formula">
$$\mathbf{H}_{\text{down}}(\mathbf{x}) = \mathbf{H}_{d_{\text{ffn}}} \mathbf{x}, \quad \mathbf{W}_{\text{down}} \leftarrow \mathbf{W}_{\text{down}} \mathbf{H}_{d_{\text{ffn}}}$$
</div>

**Online Hadamard Transform:**<div class="formula">
$$\text{FFN}(\mathbf{x}) = \mathbf{W}_{\text{down}} \mathbf{H}_{d_{\text{ffn}}} \sigma(\mathbf{W}_{\text{up}} \mathbf{x})$$
</div>

Where $\mathbf{H}_{d_{\text{ffn}}}$ is applied online with $O(d \log d)$ complexity.

---

### 1c. Multi-Head Attention Value Projection

**Per-Head Value Rotation:**<div class="formula">
$$\mathbf{W}_v^{(h)} \leftarrow \mathbf{W}_v^{(h)}\mathbf{H}_{d_h}, \quad \mathbf{W}_{\text{out}}^{(h)} \leftarrow \mathbf{H}_{d_h}\mathbf{W}_{\text{out}}^{(h)}$$
</div>

**Block-Diagonal Structure:**<div class="formula">
$$\mathbf{H}_{\text{heads}} = \text{diag}(\mathbf{H}_{d_h}, \mathbf{H}_{d_h}, ..., \mathbf{H}_{d_h}) \in \mathbb{R}^{n_h d_h \times n_h d_h}$$
</div>

### 1d. Key Rotation (Post-RoPE Compatibility)

**RoPE-Preserving Key Rotation:**<div class="formula">
$$\mathbf{K} = \text{RoPE}(\mathbf{X} \mathbf{W}_k) \mathbf{R}_{\text{post}}, \quad \mathbf{Q} = \text{RoPE}(\mathbf{X} \mathbf{W}_q) \mathbf{R}_{\text{post}}$$
</div>

---

**Attention Score Preservation:**<div class="formula">
$$\mathbf{S} = \mathbf{Q} \mathbf{K}^T = (\text{RoPE}(\mathbf{X} \mathbf{W}_q) \mathbf{R}_{\text{post}})(\text{RoPE}(\mathbf{X} \mathbf{W}_k) \mathbf{R}_{\text{post}})^T$$
$$= \text{RoPE}(\mathbf{X} \mathbf{W}_q) \text{RoPE}(\mathbf{X} \mathbf{W}_k)^T$$
</div>

Since $\mathbf{R}_{\text{post}} \mathbf{R}_{\text{post}}^T = \mathbf{I}$ for orthogonal rotations.

---

# ⚙️ Stage 2: Quantization Implementation

## 2a. Weight Quantization Methods

### GPTQ-based Quantization

**Hessian-Informed Quantization:**<div class="formula">
$$\mathbf{W}_{\text{quant}} = \arg\min_{\mathbf{W}_q} \|(\mathbf{W} - \mathbf{W}_q) \mathbf{H}^{1/2}\|_F^2$$
</div>

Where $\mathbf{H}$ is the Hessian of the loss w.r.t. weights.

**Per-Column Symmetric Quantization:**<div class="formula">
$$\mathbf{W}_q^{(j)} = \text{clamp}\left(\text{round}\left(\frac{\mathbf{W}^{(j)}}{s_j}\right), -7, 7\right) \cdot s_j$$
$$s_j = \frac{\max(|\mathbf{W}^{(j)}|)}{7}$$
</div>

---

### Round-to-Nearest (RTN) Alternative

**Direct Quantization (Calibration-Free):**<div class="formula">
$$\mathbf{W}_{\text{RTN}} = \text{round}\left(\frac{\mathbf{W}}{s}\right) \cdot s, \quad s = \frac{\max(|\mathbf{W}|)}{2^{b-1} - 1}$$
</div>

## 2b. Online Activation Quantization

### Per-Token Symmetric Quantization

**Dynamic Scale Computation:**<div class="formula">
$$s_{\text{token}} = \frac{\max(|\mathbf{x}_{\text{token}}|)}{2^{b-1} - 1}, \quad b = 4 \text{ (INT4)}$$
</div>

---

**Quantization Operation:**<div class="formula">
$$\mathbf{x}_q = \text{clamp}\left(\text{round}\left(\frac{\mathbf{x}}{s_{\text{token}}}\right), -7, 7\right)$$
</div>

**Dequantization for Computation:**<div class="formula">
$$\mathbf{y} = (\mathbf{x}_q \cdot s_{\text{token}}) \mathbf{W}_q \cdot s_{\text{weight}}$$
</div>

---

## 2c. KV Cache Quantization Strategy

### Group-wise Quantization

**Grouped Key-Value Quantization:**<div class="formula">
$$\mathbf{K}_g, \mathbf{V}_g = \text{reshape}(\mathbf{K}, \mathbf{V}) \text{ into groups of size } G$$
$$s_g^{(K)} = \frac{\max(|\mathbf{K}_g|)}{2^{b-1} - 1}, \quad s_g^{(V)} = \frac{\max(|\mathbf{V}_g|)}{2^{b-1} - 1}$$
</div>

### Asymmetric Quantization for Cache

**Zero-Point Quantization:**<div class="formula">
$$\mathbf{K}_q = \text{clamp}\left(\text{round}\left(\frac{\mathbf{K} - z}{s}\right), 0, 15\right)$$
$$z = \min(\mathbf{K}), \quad s = \frac{\max(\mathbf{K}) - \min(\mathbf{K})}{15}$$
</div>

---

### Attention Computation with Quantized Cache

**Mixed-Precision Attention:**<div class="formula">
$$\mathbf{P} = \text{softmax}\left(\frac{\mathbf{Q}_{\text{FP16}} (\mathbf{K}_q \cdot s^{(K)} + z^{(K)})^T}{\sqrt{d_k}}\right)$$
$$\mathbf{O} = \mathbf{P} (\mathbf{V}_q \cdot s^{(V)} + z^{(V)})$$
</div>

## Theoretical Guarantees

**Theorem 2 (Outlier-Free Property):**<div class="formula">
After QuaRot transformations, the maximum activation magnitude satisfies:
$$\max_{i,j} |X'_{i,j}| \leq \alpha \cdot \text{rms}(\mathbf{X})$$
where $\alpha$ is a small constant independent of outlier magnitudes.
</div>

---

# 📊 Main Results: SOTA 4-bit Performance

## Language Modeling (WikiText-2 Perplexity)

<div class="two-columns">

| Model | Method | Outliers | Perplexity |
|-------|--------|----------|------------|
| Llama2-7B | Baseline | - | 5.47 |
| | QUIK-4B | 256 | 8.87 |
| | **QuaRot** | **0** | **6.10** |
| Llama2-70B | Baseline | - | 3.32 |
| | QUIK-4B | 256 | 6.91 |
| | **QuaRot** | **0** | **3.79** |

<div>

## Zero-Shot Task Performance
- **Llama2-7B**: 99% → 94% average accuracy (4.18% drop)
- **Llama2-70B**: 99% → 98.6% average accuracy (1.09% drop)
- **No outlier channels required**

---

# ⚡ System Performance: Real Speedup & Memory Savings

## Prefill Stage Speedup (RTX 3090)
| Model | Batch Size | Sequence Length | Speedup |
|-------|------------|-----------------|---------|
| Llama2-7B | 1-64 | 2048 | **1.97×-2.16×** |
| Llama2-70B | 64 | 2048 | **3.33×** |

## Memory Savings During Decoding

<div class="two-columns">

<div>
  
**Memory Reduction**
- Llama2-7B: Up to **3.75× memory savings**
- Llama2-70B: **3.89× memory savings**
- Scales with sequence length

</div>
<div>

**Implementation Details**
- CUTLASS library for INT4 GEMM
- FlashInfer for KV cache quantization
- CUDA kernels for Hadamard transforms

</div>
</div>


<div class="highlight">Real hardware acceleration through uniform 4-bit computation</div>

---

# 🔬 Ablation Studies: Component Analysis

## Round-to-Nearest vs. GPTQ
<div class="two-columns">

<div>

**8-bit QuaRot-RTN**
- **Lossless quantization** without calibration
- FP16 equivalent performance
- No hyperparameter tuning needed

</div>

<div>

**4-bit Analysis**
- GPTQ better for smaller models
- Gap decreases with model size
- RTN viable for large models

</div>

## Group-wise Quantization Trade-offs
| Group Size | Llama2-7B | Llama2-13B | Llama2-70B |
|------------|-----------|------------|------------|
| Per-channel | 6.10 | 5.40 | 3.79 |
| 128G | **5.93** | **5.26** | **3.61** |
| 64G | **5.88** | **5.25** | **3.58** |

**Insight**: Smaller groups → better accuracy, more complexity

---

# 🏆 Key Contributions & Technical Innovations

## Algorithmic Breakthroughs
1. **Computational Invariance Extension**: Apply rotations to eliminate outliers
2. **Online Hadamard Transforms**: Runtime rotation without output change
3. **Unified 4-bit Pipeline**: All weights, activations, KV cache in 4-bit

## System Contributions
4. **Efficient Kernels**: CUTLASS-based INT4 matrix multiplication
5. **Memory Optimization**: Up to 3.89× memory savings during decoding
6. **Hardware Acceleration**: Real speedup on consumer GPUs

## Research Impact
7. **Outlier-free Quantization**: First method to completely eliminate outliers
8. **Calibration-free Option**: RTN achieves lossless 8-bit quantization
9. **End-to-end Solution**: Complete 4-bit inference pipeline

---

# 🔮 Hadamard Transform: Mathematical Foundation

## Recursive Hadamard Construction

**Base Case and Recursive Definition:**<div class="formula">
$$\mathbf{H}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}, \quad \mathbf{H}_{2^n} = \mathbf{H}_2 \otimes \mathbf{H}_{2^{n-1}}$$
</div>

**Randomized Hadamard Matrix:**<div class="formula">
$$\mathbf{Q} = \mathbf{D}_1 \mathbf{H}_{2^n} \mathbf{D}_2 \mathbf{H}_{2^n} \mathbf{D}_3$$
</div>

Where $\mathbf{D}_i = \text{diag}(d_1, d_2, ..., d_{2^n})$ with $d_j \in \{-1, +1\}$ uniformly random.

---

## Mathematical Properties

<div class="two-columns">
<div>

**Orthogonality:**<div class="formula">
$$\mathbf{H}_{2^n} \mathbf{H}_{2^n}^T = \mathbf{I}_{2^n}$$
$$\|\mathbf{H}_{2^n} \mathbf{x}\|_2 = \|\mathbf{x}\|_2$$
</div>

**Fast Computation:**<div class="formula">
$$\text{Complexity: } O(d \log d) \text{ vs. } O(d^2)$$
</div>

</div>
<div>

**Incoherence Property:**<div class="formula">
$$\max_{i,j} |\mathbf{H}_{i,j}| = \frac{1}{\sqrt{d}}$$
$$\mathbb{E}[\mathbf{H}_{i,j}^2] = \frac{1}{d}$$
</div>

**Energy Spreading:**<div class="formula">
$$\text{Var}(\mathbf{H}\mathbf{x}) = \text{Var}(\mathbf{x}) \cdot \mathbf{1}$$
</div>

</div>
</div>


---

## Multi-Head Attention Decomposition

**Kronecker Product Formulation:**<div class="formula">
$$\mathbf{H}_{\text{heads}} = (\mathbf{I}_{n_h} \otimes \mathbf{H}_{d_h})(\mathbf{H}_{n_h} \otimes \mathbf{I}_{d_h})$$
</div>

**Computational Benefit:**<div class="formula">
$$\text{Cost: } O(n_h d_h \log(d_h)) + O(n_h \log(n_h) d_h) \text{ vs. } O((n_h d_h)^2)$$
</div>

---


**Theorem 3 (Concentration Bound):**<div class="formula">
For outlier magnitude $M$ and random Hadamard $\mathbf{H}$:
$$\mathbb{P}\left[\max_i |(\mathbf{H}\mathbf{x})_i| > t\sqrt{\log d} \cdot \|\mathbf{x}\|_2/\sqrt{d}\right] \leq d^{-t^2/2}$$
</div>

**Implication:** Outliers are spread uniformly with high probability, reducing maximum magnitude from $M$ to $O(\sqrt{\log d} \cdot \text{rms}(\mathbf{x}))$.

## Implementation Optimizations

**Fast Walsh-Hadamard Transform (FWHT):**<div class="formula">
$$\text{FWHT}(\mathbf{x}, n) = \begin{cases}
\mathbf{x} & \text{if } n = 1 \\
\begin{bmatrix} \text{FWHT}(\mathbf{y}_1, n/2) + \text{FWHT}(\mathbf{y}_2, n/2) \\ \text{FWHT}(\mathbf{y}_1, n/2) - \text{FWHT}(\mathbf{y}_2, n/2) \end{bmatrix} & \text{otherwise}
\end{cases}$$
</div>

Where $\mathbf{y}_1, \mathbf{y}_2$ are first and second halves of $\mathbf{x}$.

---

# 📈 Visualization: QuaRot's Impact

## Outlier Elimination Process

```
Activation Distribution
Before Rotation:  [Large spikes representing outliers]
        

After Rotation:   [Smooth, uniform distribution]
                
```

## Performance vs. Accuracy Trade-off

<div class="two-columns">

<div>

**Quality Preservation**
- 99% zero-shot performance (70B)
- 0.47 perplexity increase (70B)
- Lossless 8-bit quantization
- **No calibration for RTN**
</div>

<div>

**Memory Efficiency**
- 4× weight compression
- 4× activation compression  
- 4× KV cache compression
- **No outlier overhead**
</div>

</div>

<div class="center blue">

**QuaRot: True 4-bit inference without compromises**
</div>

---

# 🚀 Future Directions & Extensions

<div class="two-columns">

<div>

## Technical Extensions
- **Lower Precision**: Explore INT3/INT2 with rotation
- **Other Architectures**: Apply to Vision Transformers, other models
- **Dynamic Rotation**: Adaptive rotation based on input characteristics
- **Hardware Co-design**: Custom accelerators for rotation operations

</div>

<div>

## Research Opportunities
- **Theoretical Analysis**: Deeper understanding of outlier distribution
- **Alternative Rotations**: Beyond Hadamard matrices
- **Pruning + Rotation**: Combine with structured pruning methods
- **Training Integration**: Rotation-aware training procedures

</div>
<div>
<div>

## Practical Impact
- **Democratization**: 4-bit LLMs on consumer hardware
- **Energy Efficiency**: Reduced computational requirements
- **Deployment**: Edge device LLM inference
- **Cost Reduction**: Lower serving costs for LLM applications

</div>

</div>

<div class="center green">

**QuaRot opens new possibilities for efficient LLM deployment**</div> 