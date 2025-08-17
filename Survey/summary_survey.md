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

# 🔄 Equivalent Transform Methods in LLM Quantization

**A Comprehensive Survey of Mathematical Equivalence for Efficient Quantization**

*From Scaling to Rotation: The Evolution of Transformation-Based Quantization*

---

# 🎯 Introduction: The Power of Equivalent Transformations

## What Are Equivalent Transformations?

<div class="highlight">Equivalent transformations are mathematical operations that preserve the computational output of neural networks while reshaping parameter and activation distributions to be more quantization-friendly.</div>

## Core Principle

<div class="formula">
**Mathematical Equivalence:**
$$\mathbf{Y} = \mathbf{X}\mathbf{W} = \mathbf{f}(\mathbf{X})\mathbf{g}(\mathbf{W})$$

Where $\mathbf{f}(\cdot)$ and $\mathbf{g}(\cdot)$ are invertible transformations such that:
$$\mathbf{f}(\mathbf{X})\mathbf{g}(\mathbf{W}) = \mathbf{X}\mathbf{W}$$
</div>

### Key Benefits:
- **Preserve functionality**: Exact output preservation in full precision
- **Improve quantization**: Reshape distributions for better quantization
- **Enable compression**: Maintain accuracy with aggressive bit reduction
- **Hardware efficiency**: Compatible with existing acceleration

---

# 📊 Taxonomy of Equivalent Transform Methods

## Classification by Transformation Type

<div class="two-columns">
<div>

### Scaling-Based Methods
- **SmoothQuant**: Per-channel scaling factors
- **AWQ**: Activation-aware weight scaling  
- **Outlier Suppression+**: Scaling + shifting
- **OmniQuant**: Learnable scaling and shifting

### Rotation-Based Methods
- **QuaRot**: Hadamard rotations for outlier elimination
- **SpinQuant**: Learnable orthogonal matrices
- **QUIP/QUIP#**: Incoherence processing with rotations

</div>
<div>

### Affine Methods
- **AffineQuant**: Full affine transformation matrices
- **FlatQuant**: Kronecker-decomposed affine transforms
- **OSTQuant**: Orthogonal + scaling combinations

### Permutation Methods
- **RPTQ**: Reordering for cluster-based quantization
- **InvarExplore**: Systematic invariance exploration

### Advanced Combinations
- **FPQuant**: Multiple transform types unified
- **MambaQuant**: Architecture-specific adaptations

</div>
</div>

---

# 🔧 Scaling-Based Equivalent Transformations

## Foundation: Per-Channel Scaling

### SmoothQuant: Migration Strategy

<div class="formula">
**Core Transformation:**
$$\mathbf{Y} = (\mathbf{X} \text{diag}(\mathbf{s})^{-1}) \cdot (\text{diag}(\mathbf{s}) \mathbf{W})$$

**Optimal Smoothing Factor:**
$$s_j = \frac{\max(|\mathbf{X}_j|)^\alpha}{\max(|\mathbf{W}_j|)^{1-\alpha}}$$

**Migration Parameter:** $\alpha \in [0,1]$ controls difficulty transfer from activations to weights
</div>

<div class="two-columns">
<div>

### Key Insights:
- **Difficulty Migration**: Transfer quantization challenge from activations (hard) to weights (easier)
- **Hardware Friendly**: Compatible with existing INT8 kernels
- **Calibration Efficient**: Simple statistical computation

### Applications:
- Successfully quantizes OPT-175B and BLOOM-176B
- Enables W8A8 quantization with minimal accuracy loss
- 2× memory reduction and 1.56× speedup

</div>
<div>

### Limitations:
- **Limited to per-channel**: Cannot address within-channel outliers
- **Fixed strategy**: Not adaptive to layer-specific characteristics
- **8-bit constraint**: Struggles with more aggressive quantization

### Evolution:
- **AWQ**: Adds activation awareness to scaling
- **Outlier Suppression+**: Introduces shifting parameters
- **OmniQuant**: Makes scaling learnable end-to-end

</div>
</div>

---

# 🎲 AWQ: Activation-Aware Weight Quantization

## Beyond Statistical Scaling

### Mathematical Framework

<div class="formula">
**Salient Weight Protection:**
$$\text{err}(\mathbf{W}) = ||\mathbf{W} \odot \mathbf{S}||$$

**Activation-Based Saliency:**
$$S_c = \frac{1}{N} \sum_{i=1}^{N} |X_{i,c}|$$

**Scaling Strategy:** Protect important weights based on activation magnitudes
</div>

<div class="two-columns">
<div>

### Innovation:
- **Activation Awareness**: Use activation statistics to guide weight scaling
- **Importance Weighting**: Protect salient weights from quantization error
- **Grid Search Optimization**: Find optimal scaling factors per layer

### Key Results:
- Superior to uniform scaling methods
- Maintains accuracy in weight-only quantization
- Enables deployment of large models on limited hardware

</div>
<div>

### Technical Details:
- **Per-channel scaling**: $\mathbf{W}' = \text{diag}(\mathbf{s}) \mathbf{W}$
- **Inverse scaling**: Applied to activations during inference
- **Search space**: Typically explore $\alpha \in \{0, 0.1, 0.2, ..., 1.0\}$

### Limitations:
- **Search overhead**: Requires calibration data and search time
- **Limited transformation**: Still constrained to diagonal scaling
- **Weight-only focus**: Not designed for activation quantization

</div>
</div>

---

# 🔄 OmniQuant: Learnable Equivalent Transformations

## Gradient-Based Optimization of Transforms

### Comprehensive Framework

<div class="formula">
**Linear Layer Transformation:**
$$\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{B} = [(\mathbf{X}-\delta)\oslash s] \cdot [s\odot \mathbf{W}] + [\mathbf{B} + \delta\mathbf{W}]$$

**Attention Transformation:**
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{(\mathbf{Q}\oslash s_q)(\mathbf{K}\odot s_k)^T}{\sqrt{d_k}}\right) \mathbf{V}$$
</div>

<div class="two-columns">
<div>

### Key Innovations:

**Learnable Parameters:**
- **Scaling factors** $s$: Channel-wise variance adjustment
- **Shifting factors** $\delta$: Channel-wise mean adjustment
- **Gradient optimization**: End-to-end learning of transform parameters

**Extended Scope:**
- **Linear layers**: Traditional activation-weight transforms
- **Attention operations**: Q/K scaling for attention quantization
- **Block-wise optimization**: Layer-specific parameter learning

</div>
<div>

### Technical Advantages:

**Optimization Strategy:**
- **Differentiable**: Gradient-based parameter updates
- **Block-wise**: Layer-specific adaptation
- **Joint optimization**: Simultaneous weight and activation quantization

**Performance:**
- **Superior accuracy**: Outperforms fixed scaling methods
- **Flexible application**: Works for both W-only and WA quantization
- **Scalable**: Applies to various model architectures

</div>
</div>

---

# 🌀 Rotation-Based Equivalent Transformations

## QuaRot: Outlier Elimination Through Rotation

### Theoretical Foundation

<div class="formula">
**RMSNorm Rotation Invariance:**
For orthogonal $\mathbf{Q}$ with $\mathbf{Q}\mathbf{Q}^T = \mathbf{I}$:
$$\text{RMSNorm}(\mathbf{X}) = \text{RMSNorm}(\mathbf{X}\mathbf{Q}^T)\mathbf{Q}$$

**Linear Layer Equivalence:**
$$\mathbf{Y} = \text{RMSNorm}(\mathbf{X}) \mathbf{W} = \text{RMSNorm}(\mathbf{X}') \mathbf{W}'$$
Where $\mathbf{X}' = \mathbf{X}\mathbf{Q}^T$, $\mathbf{W}' = \mathbf{Q}\mathbf{W}$
</div>

<div class="two-columns">
<div>

### Hadamard Construction:

<div class="formula">
**Randomized Hadamard:**
$$\mathbf{Q} = \mathbf{D}_1 \mathbf{H} \mathbf{D}_2 \mathbf{H} \mathbf{D}_3$$

Where $\mathbf{D}_i = \text{diag}(\pm 1)$ and $\mathbf{H}$ is the Hadamard matrix
</div>

### Key Properties:
- **Energy redistribution**: Spreads outliers across all channels
- **Computational invariance**: Preserves exact output
- **End-to-end**: Applies to weights, activations, and KV cache

</div>
<div>

### Implementation Strategy:

**Two-Stage Process:**
1. **Model rotation**: Apply transformations to weights offline
2. **Uniform quantization**: Standard 4-bit quantization everywhere

**Components:**
- **RMSNorm fusion**: Absorb normalization parameters
- **Weight transformation**: Offline rotation application  
- **Online rotations**: Fast Hadamard transforms during inference

### Results:
- **LLaMA-2-70B**: ≤0.47 perplexity increase with 4-bit quantization
- **True end-to-end**: All components in 4-bit including KV cache
- **Hardware acceleration**: Standard INT4 operations throughout

</div>
</div>

---

# 🎯 SpinQuant: Learnable Rotation Optimization

## Optimizing Rotation Matrices for Quantization

### Advanced Rotation Strategy

<div class="formula">
**Learnable Rotation Objective:**
$$\mathbf{R}^* = \arg\min_{\mathbf{R} \in \mathcal{M}} \mathcal{L}_Q(\mathbf{R}|\mathbf{W},\mathbf{X})$$

Where $\mathcal{M}$ is the Stiefel manifold (orthogonal matrices)

**Multiple Rotation Types:**
- $R_1$: Mergeable rotation fused into weights
- $R_2$: Value-output rotation for attention
- $R_3$: Non-mergeable rotation for Q/K (optional)
</div>

<div class="two-columns">
<div>

### Technical Innovation:

**Three-Rotation System:**
- **$R_1$ (Global)**: Applied to all linear weights, fully mergeable
- **$R_2$ (Attention)**: Value and output projection rotation
- **$R_3$ (Q/K)**: Query and key rotation (adds overhead)

**Optimization:**
- **End-to-end training**: Minimize quantization loss directly
- **Stiefel manifold**: Constrained optimization on orthogonal matrices
- **13-point improvement**: Over random Hadamard rotations

</div>
<div>

### Performance Characteristics:

**Advantages:**
- **Learned adaptation**: Rotation matrices optimized for specific models
- **Flexible design**: Multiple rotation strategies available
- **Superior results**: Outperforms fixed rotation methods

**Trade-offs:**
- **Training cost**: Requires end-to-end optimization
- **Complexity**: Multiple rotation types to manage
- **Hardware impact**: Some rotations add runtime overhead

</div>
</div>

---

# 📐 Affine-Based Equivalent Transformations

## FlatQuant: Learnable Affine Transformations

### Mathematical Framework

<div class="formula">
**General Affine Transformation:**
$$\mathbf{Y} = (\mathbf{X} \text{diag}(\mathbf{c}) \mathbf{P}) (\mathbf{P}^{-1} \text{diag}(\mathbf{c})^{-1} \mathbf{W}^\top)$$

**Optimization Objective:**
$$\mathbf{P}^*, \mathbf{c}^* = \arg\min_{\mathbf{P}, \mathbf{c}} \| \mathbf{Y} - \mathcal{Q}(\mathbf{X}') \mathcal{Q}(\mathbf{W}') \|_F^2$$

**Kronecker Decomposition:**
$$\mathbf{P} = \mathbf{P}_1 \otimes \mathbf{P}_2$$
</div>

<div class="two-columns">
<div>

### Efficiency Innovation:

**Parameter Reduction:**
- **Full matrix**: $d^2$ parameters  
- **Kronecker**: $n_1^2 + n_2^2$ parameters
- **Optimal**: $n_1 = n_2 = \sqrt{d}$ → $2d$ parameters
- **Example**: LLaMA-3-70B: 67M → 8K parameters (8000× reduction)

### Implementation:
- **Vec-Kronecker identity**: Efficient transform via reshape operations
- **$O(d^{1.5})$ complexity**: vs $O(d^2)$ for full matrix
- **Fused kernels**: Single CUDA kernel for all operations

</div>
<div>

### Performance Results:

**SOTA Accuracy:**
- **LLaMA-3-70B**: 0.9% accuracy drop with W4A4
- **7.5% improvement**: Over SpinQuant baseline
- **2.3× speedup**: In prefill operations

**Technical Advantages:**
- **Layer-specific**: Adaptive transformations per layer
- **Fast calibration**: 2-6 hours for large models
- **Practical deployment**: Minimal runtime overhead

### Applications:
- **Best W4A4 results**: Current state-of-the-art
- **Production ready**: Deployed in real systems
- **Broad compatibility**: Works across model families

</div>
</div>

---

# 🔀 Advanced and Hybrid Methods

## OSTQuant: Orthogonal + Scaling Combination

### Unified Framework

<div class="formula">
**Transformation Pair:**
$$\mathbf{T} = \mathbf{\Lambda} \mathbf{O}$$

Where $\mathbf{\Lambda}$ is diagonal scaling and $\mathbf{O}$ is orthogonal matrix

**Forward Process:**
$$\mathbf{y} = \mathcal{Q}(\mathbf{x}\mathbf{W}_1 \mathbf{O} \mathbf{\Lambda}) \mathcal{Q}(\mathbf{\Lambda}^{-1}\mathbf{O}^T \mathbf{W}_2)$$
</div>

<div class="two-columns">
<div>

### Multi-Level Application:

**Intra-Block Transformations:**
- **Four transformation pairs**: Per transformer block
- **Learnable parameters**: Both scaling and rotation matrices
- **Local optimization**: Block-wise parameter learning

**Inter-Block Transformations:**
- **Global rotation**: $\mathbf{R}_{res}$ for residual connections
- **Scaling matrices**: $\mathbf{S}^i_{attn}$, $\mathbf{S}^i_{ffn}$ for smoothing
- **Residual path**: Rotation propagates through entire model

</div>
<div>

### Key Innovation:

**Combination Benefits:**
- **Orthogonal**: Outlier reduction and energy redistribution
- **Scaling**: Channel-wise variance balancing
- **Synergy**: Combined effect exceeds individual contributions

**Global Perspective:**
- **Network-wide**: Transformations span multiple layers
- **Residual awareness**: Leverages transformer architecture
- **Overfitting prevention**: Global equivalence preservation

</div>
</div>

---

# 🔄 RPTQ: Reordering and Permutation

## Cluster-Based Quantization Through Reordering

### Mathematical Formulation

<div class="formula">
**Reordering Matrix:**
$$\mathbf{P}_{\text{reorder}} \in \{0,1\}^{d \times d}$$

Each row and column contains exactly one '1' (permutation matrix)

**Cluster-Based Quantization:**
$$\mathbf{X}' = \mathbf{X} \mathbf{P}_{\text{reorder}}$$
$$\mathbf{W}' = \mathbf{P}_{\text{reorder}}^T \mathbf{W}$$
</div>

<div class="two-columns">
<div>

### Core Concept:

**Activation Clustering:**
- **Column sorting**: Group similar activation patterns
- **Cluster quantization**: Different quantization parameters per cluster
- **Permutation equivalence**: Reordering preserves computation

### Technical Details:
- **Statistical grouping**: Based on activation magnitude distributions
- **Per-cluster parameters**: Separate scales and zero-points
- **Matrix representation**: Permutation as special case of affine transform

</div>
<div>

### Advantages and Limitations:

**Benefits:**
- **Fine-grained**: More precise than per-channel methods
- **Adaptive**: Clusters adapt to data characteristics
- **Compatible**: Can combine with other transformations

**Constraints:**
- **Limited scope**: Only permutation, not general rotation
- **Clustering overhead**: Requires clustering algorithm
- **Implementation complexity**: More sophisticated than diagonal scaling

</div>
</div>

---

# 🧪 InvarExplore: Systematic Invariance Exploration

## Comprehensive Framework for Transform Discovery

### Theoretical Foundation

<div class="formula">
**Constrained Optimization:**
$$\mathbf{T}^* = \arg\min_{\mathbf{T}} \mathcal{L}_{\text{quant}}(\mathbf{T}(\mathbf{\theta}_0))$$
$$\text{subject to: } \mathcal{M}(\mathbf{T}(\mathbf{\theta}_0)) = \mathcal{M}(\mathbf{\theta}_0)$$

**Multiple Invariance Types:**
- **Scaling invariance**: Diagonal transformations
- **Permutation invariance**: Reordering operations  
- **Rotation invariance**: Orthogonal transformations
</div>

<div class="two-columns">
<div>

### Systematic Exploration:

**Invariance Categories:**
- **Weight scaling**: Channel-wise and tensor-wise
- **Activation permutation**: Input reordering
- **Combined transforms**: Multiple invariances simultaneously

**Optimization Strategy:**
- **Gradient-based**: Differentiable parameter learning
- **Constrained search**: Respect invariance properties
- **Multi-objective**: Balance accuracy and efficiency

</div>
<div>

### Research Contributions:

**Framework Benefits:**
- **Systematic**: Comprehensive exploration of transform space
- **Discoverable**: Can find novel transformation combinations  
- **Flexible**: Adapts to different model architectures

**Practical Impact:**
- **Method validation**: Compares different transform approaches
- **Design guidance**: Informs future transform method development
- **Theoretical insight**: Understanding of transform effectiveness

</div>
</div>

---

# 📊 Comparative Analysis of Transform Methods

## Performance and Characteristics Comparison

<div class="two-columns">
<div>

### Method Complexity Comparison:

| **Method** | **Parameters** | **Optimization** | **Runtime Overhead** |
|------------|----------------|------------------|---------------------|
| SmoothQuant | $O(d)$ | Statistical | None |
| AWQ | $O(d)$ | Grid Search | None |
| OmniQuant | $O(d)$ | Gradient | None |
| QuaRot | $O(d^2)$ | None | Low |
| SpinQuant | $O(d^2)$ | End-to-end | Medium |
| FlatQuant | $O(d)$ | Gradient | None |

### Accuracy vs Efficiency Trade-offs:

**High Accuracy, High Cost:**
- SpinQuant: Best learned rotations, training required
- FlatQuant: SOTA W4A4, calibration needed

**Balanced:**
- OmniQuant: Good accuracy, reasonable cost
- QuaRot: Good accuracy, no calibration

</div>
<div>

### Application Scenarios:

**Production Deployment:**
- **SmoothQuant**: Simple W8A8, proven reliability
- **FlatQuant**: SOTA W4A4, maximum compression
- **QuaRot**: End-to-end 4-bit, no calibration needed

**Research and Development:**
- **SpinQuant**: Learning-based optimization
- **OSTQuant**: Multi-level transformation exploration
- **InvarExplore**: Systematic method discovery

### Hardware Considerations:

**Mergeable Transforms:**
- No runtime overhead: SmoothQuant, AWQ, OmniQuant, FlatQuant
- Minimal overhead: QuaRot (fast Hadamard)
- Higher overhead: SpinQuant (general rotations)

</div>
</div>

---

# 🔄 Transform Method Selection Guide

## Choosing the Right Transformation Approach

<div class="two-columns">
<div>

### For Production Deployment:

**W8A8 Quantization:**
- **SmoothQuant**: Proven, simple, hardware-friendly
- **OmniQuant**: Better accuracy, learnable parameters

**W4A4 Quantization:**
- **FlatQuant**: Current SOTA, best accuracy
- **QuaRot**: No calibration, end-to-end solution

**Weight-Only Quantization:**
- **AWQ**: Activation-aware, widely adopted
- **SpinQuant**: Best accuracy with training budget

</div>
<div>

### For Research and Development:

**Novel Architecture Design:**
- **OSTQuant**: Multi-level transformation exploration
- **InvarExplore**: Systematic invariance discovery

**Method Comparison:**
- **Framework flexibility**: Try multiple approaches
- **Ablation studies**: Understand component contributions

### Key Decision Factors:

**Accuracy Requirements:**
- Critical applications: FlatQuant, SpinQuant
- Balanced needs: OmniQuant, QuaRot
- Simple deployment: SmoothQuant, AWQ

**Resource Constraints:**
- No calibration data: QuaRot
- Limited training time: SmoothQuant, AWQ
- Maximum accuracy: FlatQuant, SpinQuant

</div>
</div>

---

# 🔮 Future Directions in Equivalent Transforms

## Emerging Trends and Research Opportunities

<div class="two-columns">
<div>

### Algorithmic Advances:

**Hybrid Approaches:**
- **Multi-transform combination**: Rotation + scaling + shifting
- **Architecture co-design**: Transforms designed with models
- **Dynamic adaptation**: Runtime transform adjustment

**Theoretical Understanding:**
- **Optimal transforms**: Mathematical characterization
- **Transform limits**: Fundamental bounds on effectiveness
- **Invariance discovery**: Systematic exploration of new invariances

**Automation:**
- **Neural architecture search**: Automated transform discovery
- **Differentiable transforms**: End-to-end learnable design
- **Meta-learning**: Transfer transform knowledge across models

</div>
<div>

### System Integration:

**Hardware Co-design:**
- **Custom accelerators**: Hardware optimized for specific transforms
- **Mixed-precision support**: Selective transform application
- **Energy efficiency**: Power-aware transform selection

**Software Frameworks:**
- **Unified APIs**: Common interface for different transforms
- **Compiler integration**: Automatic transform insertion
- **Deployment optimization**: Runtime transform selection

### Broader Applications:

**Beyond LLMs:**
- **Vision transformers**: Image-specific transform design
- **Multimodal models**: Cross-modal transform coordination
- **Domain adaptation**: Task-specific transform optimization

</div>
</div>

---

# 🏆 Conclusion: The Transformation Revolution

## Key Insights and Takeaways

<div class="two-columns">
<div>

### Fundamental Principles:

<div class="highlight">Equivalent transformations have emerged as the most effective approach for enabling aggressive quantization while maintaining model quality.</div>

**Core Insights:**
- **Mathematical rigor**: Exact equivalence preservation is crucial
- **Distribution shaping**: Transform effectiveness depends on quantization-friendliness
- **Hardware compatibility**: Mergeable transforms enable acceleration
- **Layer adaptation**: Per-layer optimization yields best results

### Method Evolution:

**Progression:**
1. **Simple scaling** (SmoothQuant) → Statistical difficulty migration
2. **Learnable scaling** (OmniQuant) → Gradient-based optimization  
3. **Rotation methods** (QuaRot) → Outlier elimination
4. **Affine transforms** (FlatQuant) → Comprehensive reshape optimization

</div>
<div>

### Practical Impact:

**Deployment Success:**
- **Production ready**: Multiple methods proven in real applications
- **Hardware acceleration**: Compatible with existing inference engines
- **Memory reduction**: 4-8× compression with minimal accuracy loss
- **Cost savings**: Significant infrastructure cost reduction

### Future Outlook:

**Transformation-First Design:**
- **Model architecture**: Design models for transformation compatibility
- **Training integration**: Build transforms into training process
- **System optimization**: End-to-end transform-aware systems

<div class="highlight">The future of efficient LLMs lies in sophisticated equivalent transformations that make aggressive quantization not just possible, but practical for widespread deployment.</div>

</div>
</div>

---

# 📚 References and Resources

## Key Papers and Implementations

<div class="two-columns">
<div>

### Foundational Works:
- **SmoothQuant**: "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models" (ICML 2023)
- **AWQ**: "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration" (MLSys 2024)
- **QuaRot**: "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs" (NeurIPS 2024)

### Advanced Methods:
- **OmniQuant**: "OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models" (ICLR 2024)
- **FlatQuant**: "FlatQuant: Flatness Matters for LLM Quantization" (ICML 2025)
- **SpinQuant**: "SpinQuant: LLM quantization with learned rotations" (ICML 2024)

</div>
<div>

### Implementation Resources:
- **SmoothQuant**: `github.com/mit-han-lab/smoothquant`
- **AWQ**: `github.com/mit-han-lab/llm-awq`
- **QuaRot**: `github.com/spcl/QuaRot`
- **OmniQuant**: `github.com/OpenGVLab/OmniQuant`
- **FlatQuant**: `github.com/ruikangliu/FlatQuant`

### Community:
- **MLSys conferences**: Leading venue for system-oriented research
- **NeurIPS/ICML workshops**: Efficiency and compression tracks
- **Open source**: Active development in quantization libraries

</div>
</div>

**The equivalent transformation revolution continues to shape the future of efficient LLM deployment.** 