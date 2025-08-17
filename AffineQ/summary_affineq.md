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
  .three-columns {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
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

# AffineQuant: Affine Transformation Quantization for Large Language Models

**Xiamen University, ByteDance Inc., Peng Cheng Laboratory**

*Direct optimization using equivalent affine transformations in PTQ*

---

# 🎯 Motivation: Expanding the Optimization Space

## Post-Training Quantization Limitations
- **Resource Requirements**: LLMs need significant compression for deployment
- **PTQ Popularity**: Cost-effective, no training data requirements
- **Current Constraints**: Limited to scaling transformations only

## The Evolution of Equivalent Transformations

<div class="two-columns">

**Traditional Methods**
- AWQ: Scale optimization
- SmoothQuant: Smoothing factors
- OmniQuant: Block-wise scale & shift

**Key Limitation**
- Restricted to 1D scaling/shifting
- Limited optimization scope
- Significant errors in low-bit scenarios

</div>

<div class="highlight">Need: Expand optimization scope beyond simple scaling</div>

---

# 🔍 Problem: Limited Transformation Space

## Current Equivalent Transformation Types

**Scaling Transformation**: `s × W`
**Translation Transformation**: `W + b`  
**Reordering Transformation**: Permutation matrices

## Why This Matters
<div class="formula">
Different transformations are orthogonal → Each expands parameter optimization space → Performance improvement
</div>

## The Missing Piece
- **Higher-dimensional transformations** largely unexplored
- **Matrix transformations** can provide richer optimization space
- **Affine transformations** combine scaling, translation, and rotation

<div class="highlight">Key Insight: Affine transformations can significantly expand the optimization space for better quantization</div>

---

# 💡 Core Innovation: Affine Transformation Quantization


**Affine Transformation for Linear Layer:**<div class="formula">
$$\mathbf{Y} = \mathbf{X} \mathbf{W} \rightarrow \mathbf{Y} = (\mathbf{X} \mathbf{A}^{-1}) (\mathbf{A} \mathbf{W})$$
</div>

**Where:**
- $\mathbf{A}$: Learnable affine transformation matrix
- $\mathbf{A}^{-1}$: Inverse transformation (applied to activations)
- Maintains computational equivalence

**Optimization Objective**<div class="formula">
$$\mathbf{A}^* = \arg\min_{\mathbf{A}} \|\mathbf{Q}(\mathbf{A}\mathbf{W})\mathbf{A}^{-1}\mathbf{X} - \mathbf{W}\mathbf{X}\|_F^2$$
</div>

**Key Advantage**: Weights can be optimized to any position in high-dimensional space

---

# 🛠️ Method: Gradual Mask Optimization


**Problem**: Matrix $\mathbf{A}$ must remain invertible during optimization

**Solution**: Levy-Desplanques Theorem: Strictly diagonally dominant matrices are always invertible


**Gradual Mask Matrix:**<div class="formula">
$$GM_{ij} = \begin{cases} 
1 & \text{if } i = j \\
\alpha^{|i-j|} & \text{if } i \neq j
\end{cases}$$
</div>

**Where:** $0 < \alpha < 1$ is the stability factor

## How It Works
- **Diagonal elements**: Always optimized (no constraint)
- **Off-diagonal elements**: Gradually unfrozen based on distance from diagonal
- **Ensures**: Strict diagonal dominance throughout optimization

---

# ⚙️ Algorithm: Implementation Details

## Forward and Backward Pass

**Forward Pass:**<div class="formula">
$$\mathbf{A}^*_e = \mathbf{A}_e \circ GM_e$$
</div>

**Backward Pass:**<div class="formula">
$$\mathbf{A}_{e+1} = \mathbf{A}_e + \eta \cdot GM_e \circ \frac{\partial L}{\partial \mathbf{A}^*_e}$$
</div>

---

# ⚙️ Algorithm: Implementation Details

## Key Algorithm Features

<div class="two-columns">

**Stability Guarantees**
- Levy-Desplanques theorem compliance
- Invertibility maintained throughout
- Stable convergence properties

**Practical Considerations**
- Diagonal initialization
- Float/double precision options
- Matrix fusion for efficiency

</div>

## Parameter Selection
- Smaller models: $\alpha = 1$ (full optimization)
- Larger models: $\alpha \in \{1e-2, 1e-3, 1e-4\}$
- Lower bits: Smaller $\alpha$ for stability

---

# 📊 Main Results: SOTA Performance

## Language Modeling (WikiText-2 Perplexity)

<div class="two-columns">

<div>

### OPT Models (W4A16)
| Model | RTN | GPTQ | OmniQuant | **AffineQuant** |
|-------|-----|------|-----------|----------------|
| 125M | 37.28 | 31.43 | 29.45 | **28.39** |
| 1.3B | 48.17 | 15.56 | 15.04 | **14.92** |
| 6.7B | 12.10 | 11.41 | 11.03 | **10.96** |

</div>

<div>

## Weight-Activation Quantization (W4A4)

### LLaMA2-7B Performance
- **C4 Dataset**: 15.76 (**2.26↓** vs 18.02 in OmniQuant)
- **WikiText-2**: 12.69 (**1.57↓** vs 14.26 in OmniQuant)

### Zero-Shot Tasks (LLaMA-30B W4A4)
- **Average Accuracy**: 58.61% (**1.98%↑** vs 56.63% in OmniQuant)

---

# 🔬 Ablation Studies: Understanding AffineQuant


<div class="two-columns">

<div>

## Loss vs. Performance Correlation

**Strong Correlation Observed**
- LLaMA-7B: 0.96 correlation coefficient
- OPT-6.7B: 0.95 correlation coefficient
- Last block loss predicts overall performance

**Optimization Effectiveness**
- Consistently lower MSE loss during training
- Stable convergence across model sizes
- Robust to different quantization configs

</div>

<div>

## Gradual Mask Analysis

**Stability Factor Impact:**
- $\alpha = 1$: Full optimization (small models)
- $\alpha < 1$: Controlled optimization (large models)
- $\alpha \rightarrow 0$: Equivalent to OmniQuant

**Precision Analysis:**
- Double precision: Better for smaller models
- Float precision: Sufficient for larger models
- No inference overhead after fusion

</div>

</div>

---

# ⚡ Efficiency & System Implementation

<div class="two-columns">

<div>

## Optimization Efficiency
**Matrix Operations**
- PyTorch linear algebra support
- Float/double precision options
- Memory consumption analysis provided

**Training Speed**
- Comparable to other PTQ methods
- Gradual unfreezing reduces computation
- Efficient matrix inverse computation

</div>

<div>

## Inference Efficiency

**Matrix Fusion Strategy:**
- Linear layers: Fuse $\mathbf{A}$ with weights and bias
- LayerNorm: Optimize diagonal only for fusion
- **No additional overhead** during inference

**Performance:**
- Half-precision inference after optimization
- Speed consistent with other methods
- Memory footprint unchanged

</div>

</div>


<div class="highlight">AffineQuant achieves superior performance without runtime overhead</div>

---

# 🎯 Specific Improvements: Low-Bit & Small Models

<div class="two-columns">

<div>

## Where AffineQuant Excels Most

**Low-Bit Quantization:**
- W2A16G128 on OPT-125M: **5.10 perplexity reduction**
- W3A16 configurations: Consistent large improvements
- Critical for edge device deployment

**Small Model Performance:**
- OPT-125M to OPT-1.3B: Significant gains
- Enables practical deployment of smaller models
- Maintains quality under aggressive quantization

</div>

<div>

## Technical Reasons for Success


**Expanded Optimization Space**
- Matrix transformations vs. vector scaling
- Higher-dimensional parameter space
- Better error minimization capability

**Stable Optimization**
- Gradual mask prevents instability
- Diagonal dominance guarantee
- Robust convergence properties

</div>

---

# 🏆 Key Contributions & Technical Innovations

## Algorithmic Breakthroughs
1. **Affine Transformation PTQ**: First to use full matrix transformations
2. **Gradual Mask Optimization**: Novel approach ensuring invertibility
3. **Theoretical Foundation**: Levy-Desplanques theorem application

## System Contributions
4. **Zero Overhead Implementation**: Matrix fusion eliminates runtime cost
5. **Precision Analysis**: Float vs. double precision trade-offs
6. **Scalable Design**: Adaptive stability factors for different model sizes

## Research Impact
7. **Optimization Space Expansion**: Demonstrates importance of richer transformations
8. **Low-Bit Enablement**: Makes aggressive quantization practical
9. **Edge Deployment**: Enables LLM deployment on resource-constrained devices

---

# 🔮 Technical Deep Dive: Mathematical Insights


## Why Affine Transformations Work

**Geometric Interpretation:**
<div class="formula">
Affine transformations can rotate, scale, and translate weight vectors to optimal quantization positions
</div>

<div class="two-columns">

<div>

**Traditional Scaling**
- Limited to axis-aligned transformations
- Cannot address complex weight distributions
- 1D optimization space

</div>

<div>

**Affine Transformations**
- Full matrix optimization space
- Can handle complex correlations
- Optimal positioning for quantization

</div>
<div>

---

# 🔮 Technical Deep Dive: Mathematical Insights


## Levy-Desplanques Theorem in Practice

**Theorem Statement:**
If $|a_{ii}| > \sum_{j \neq i} |a_{ij}|$ for all $i$, then matrix $\mathbf{A}$ is invertible.

**Our Application:**
- Diagonal initialization ensures initial dominance
- Gradual mask maintains dominance during optimization
- Theoretical guarantee of invertibility

---

# 📈 Visualization: AffineQuant's Impact

## Transformation Effects Comparison

```
Weight Distribution Optimization:

Scaling Only:     [Limited 1D adjustment]
    ○ → ○─────○

Translation:      [Offset adjustment]  
    ○ → ○ ○ ○

Affine Transform: [Full 2D optimization]
    ○     ○
      ╲ ╱
       ○  ← Optimal position
      ╱ ╲
    ○     ○
```

---

# 📈 Performance vs. Method Complexity



<div class="two-columns">

<div>

**Quantization Quality**
- RTN: Basic rounding
- GPTQ: Advanced weight optimization  
- OmniQuant: Scale + shift optimization
- **AffineQuant**: Full matrix optimization

</div>

<div>

**Deployment Benefits**
- Better low-bit performance
- Smaller model enablement
- Edge device deployment
- No inference overhead

</div>

</div>


<div class="center blue">

**AffineQuant: Maximum optimization space with practical efficiency**

</div>

---

# 🚀 Future Directions & Research Opportunities

## Technical Extensions

<div class="three-columns">

<div>

**Algorithm Improvements**
- Block-wise affine transformations
- Attention-specific optimizations
- Dynamic stability factor scheduling
- Mixed-precision affine matrices

</div>

<div>

**Theoretical Analysis**
- Convergence guarantees
- Optimal stability factor selection
- Alternative dominance criteria
- Error propagation analysis

</div>

<div>

**System & Applications**
- Hardware-specific implementations
- Quantization-aware affine design
- Memory-efficient algorithms
- Real-time inference systems

</div>

</div>

## Broader Impact
- **Democratization**: Enables LLM deployment on edge devices
- **Energy Efficiency**: Reduces computational requirements significantly
- **Research Direction**: Opens new path for equivalent transformation research
- **Industrial Adoption**: Practical solution for production deployment

<div class="center green">

**AffineQuant paves the way for next-generation quantization methods**
</div> 