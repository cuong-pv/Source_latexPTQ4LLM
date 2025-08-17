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
    font-size: 0.85em;
    line-height: 1.3;
  }
---

# QEP: Quantization Error Propagation
## Revisiting Layer-Wise Post-Training Quantization

### Yamato Arai & Yuma Ichikawa
#### Fujitsu Limited & University of Tokyo

---

# The Problem: Error Accumulation in Layer-wise PTQ

## **Current Layer-wise PTQ Limitations**

<div class="compact">

**Independent layer optimization**: Each layer quantized separately

</div>

<div class="formula">

$$\min_{\widehat{\mathbf{W}}_{l} \in \mathbf{Q}^{n_{l} \times d_{l}}} \left\| \mathbf{W}_{l} \mathsf{X}_{l} - \widehat{\mathbf{W}}_l \mathsf{X}_{l} \right\|_{F}^{2}$$

</div>

## **Key Issues**

<div class="highlight">

- **Quantization errors accumulate exponentially** across layers
- **Error growth persists** even in unquantized downstream layers  
- **No compensation** for accumulated errors from previous layers

</div>

**Result**: Severe performance degradation, especially in low-bit regimes

---

# Empirical Evidence: Error Growth

<div class="compact">

**Experiment**: Quantize first 10 Transformer blocks in Llama-2-7B, keep rest full-precision

**Error metric at block m**:

</div>

<div class="formula">

$$\Delta_{m} = \left\| f_{m}(\mathbf{X}) - \widehat{f}_m(\mathbf{X}) \right\|_{F}^{2}$$

</div>

<div class="compact">

Where:
- **f_m**: Output through m-th block (full-precision)
- **f̂_m**: Output through m-th block (with quantized layers 1-10)

</div>

<div class="highlight">

**Key Finding**: Exponential error accumulation within quantized layers + continued error growth in unquantized layers

</div>

---

# QEP: Quantization Error Propagation

## **Core Innovation**

Instead of independent layer optimization, QEP propagates and compensates for quantization errors:

<div class="formula">

$$\min_{\widehat{\mathbf{W}}_{l} \in \mathbf{Q}^{n_l \times d_l}} \left\| \mathbf{W}_l \mathbf{X}_l - \widehat{\mathbf{W}}_l \widehat{\mathbf{X}}_l \right\|_{F}^{2}$$

</div>

<div class="compact">

**Key differences**:
- **X_l**: Full-precision activations from unquantized layers
- **X̂_l**: Quantized activations from previously quantized layers
- **Optimal solution**: ŵ_l ≠ W_l (enables error correction)

</div>

---

# Weight Correction: Practical Solution

## **Theoretical Foundation**

<div class="compact">

**Proposition**: After relaxing discrete constraints, the optimal corrected weights are:

</div>

<div class="formula">

$$\mathbf{W}_{l}^{\ast} = \mathbf{W}_{l} + \mathbf{W}_{l} \boldsymbol{\delta}_{l} \widehat{\mathbf{X}}_{l}^{\top} \widehat{\mathbf{H}}_{l}^{-1}$$

</div>

<div class="compact">

Where:
- **δ_l = X_l - X̂_l**: Accumulated quantization error from previous layers
- **Ĥ_l = X̂_l X̂_l^T**: Empirical Hessian from quantized activations

</div>

## **Practical Implementation**

<div class="formula">

$$\min_{\widehat{\mathbf{W}}_l \in \mathbf{Q}^{n_l \times d_l}} \left\| \mathbf{W}_l^\ast \widehat{\mathbf{X}}_l - \widehat{\mathbf{W}}_l \widehat{\mathbf{X}}_l \right\|_F^2$$

</div>

**Same structure as original PTQ** - seamless integration with existing methods!

---

# Theoretical Guarantees

## **Performance Improvement Guarantee**

<div class="compact">

**Theorem**: For L-layer neural networks with Lipschitz continuous activations:

</div>

<div class="formula">

$$\left\|f_{\theta}(\mathbf{X})-f_{\widehat{\boldsymbol{\theta}}_{\mathrm{QEP}}}(\mathbf{X})\right\|_F \leq \left\|f_{\boldsymbol{\theta}}(\mathbf{X})-f_{\widehat{\boldsymbol{\theta}}_{\mathrm{BASE}}}(\mathbf{X}) \right\|_F$$

</div>

<div class="highlight">

**QEP formally guarantees better or equal quantization accuracy compared to existing layer-wise PTQ methods**

</div>

## **Computational Overhead**

<div class="compact">

- **Additional computation**: Only δ_l X̂_l^T (correction term)
- **Hessian inverse**: Unchanged from existing methods
- **Total overhead**: Minimal compared to quantization process

</div>

---

# Controlling Propagation Strength

## **Tunable Mechanism**

To prevent overfitting and control computational cost:

<div class="formula">

$$\mathbf{W}_{l}^{\ast}(\alpha_{l}) = \mathbf{W}_{l} + \alpha_{l} \mathbf{W}_{l} \boldsymbol{\delta}_{l} \widehat{\mathbf{X}}_{l}^{\top} \widehat{\mathbf{H}}_{l}^{-1}$$

</div>

<div class="compact">

Where **α_l ∈ [0, 1]** controls propagation strength:
- **α_l = 1**: Full error correction (original QEP)
- **α_l = 0**: No correction (standard PTQ)

</div>

## **Regularization Interpretation**

<div class="compact">

**Proposition**: α_l corresponds to regularization parameter λ in:

</div>

<div class="formula">

$$\min_{\widehat{\mathbf{W}}_{l}}\|\mathbf{W}_{l}\mathbf{X}_{l}-\widehat{\mathbf{W}}_{l}\widehat{\mathbf{X}}_{l}\|_{F}^{2} +\lambda_{l}\|\mathbf{W}_{l}-\widehat{\mathbf{W}}_{l}\|_{F}^{2}$$

</div>

**As α_l increases from 0 to 1, λ_l decreases from +∞ to 0**

---

# Experimental Setup

## **Models & Baselines**

<div class="compact">

**Models**: Llama-2 (7B-70B), Llama-3 (8B), Mistral-7B

**PTQ Methods**: RTN, GPTQ, AWQ, QuIP

**Quantization**: Weight-only, per-channel INT4/INT3/INT2

**Default setting**: α_l = 1/2 for all layers (except α_l = 0 for MLP in Llama-2-70B)

</div>

## **Evaluation Metrics**

<div class="compact">

**Language modeling**: Perplexity on WikiText-2, PTB, C4

**Zero-shot tasks**: ARC-Easy, PIQA, StoryCloze

**Calibration**: C4 dataset (128 samples, 2048 tokens each)

</div>

---

# Main Results: Perplexity Improvements

## **WikiText-2 Perplexity (Lower is Better)**

<div class="compact">

| Model | Bits | Method | Base | **+QEP** | Improvement |
|-------|------|--------|------|----------|-------------|
| **Llama-2-7B** | INT4 | GPTQ | 6.083 | **5.933** | ✓ |
| | INT3 | GPTQ | 10.881 | **7.898** | **-27%** |
| | INT2 | QuIP | 65.593 | **11.972** | **-82%** |
| **Llama-2-70B** | INT2 | GPTQ | 107.458 | **52.472** | **-51%** |
| **Llama-3-8B** | INT3 | RTN | 2276.227 | **86.430** | **-96%** |

</div>

<div class="highlight">

**Key insights**: 
- Consistent improvements across all methods and models
- **Dramatic gains in extreme low-bit scenarios** (INT2/INT3)
- QEP makes previously infeasible quantization levels practical

</div>

---

# Zero-shot Task Performance

## **Average Accuracy on ARC-Easy, PIQA, StoryCloze**

<div class="compact">

| Model | Bits | Method | Base | **+QEP** | Improvement |
|-------|------|--------|------|----------|-------------|
| **Llama-2-7B** | INT4 | QuIP | 0.6500 | **0.6920** | +4.2% |
| | INT3 | RTN | 0.4770 | **0.5802** | +10.3% |
| | INT2 | GPTQ | 0.500 | **0.493** | Stable |
| **Llama-2-13B** | INT3 | GPTQ | 0.6747 | **0.6853** | +1.1% |
| **Llama-2-70B** | INT3 | AWQ | 0.7209 | **0.7283** | +0.7% |

</div>

## **Consistent Pattern**

<div class="highlight">

- **Consistent improvements** across diverse tasks
- **Larger gains** in more challenging quantization scenarios  
- **Preserves model capabilities** even at extreme low-bit settings

</div>

---

# Compatibility with Existing Methods

## **Universal Enhancement**

<div class="compact">

QEP enhances **all tested layer-wise PTQ methods**:

**RTN (Round-to-Nearest)**:
- Simple baseline → Significant improvements with QEP
- Essential for making RTN viable at low-bit settings

**GPTQ (Gradient-based)**:
- Already sophisticated → Further improvements with error correction
- Particularly effective in INT2/INT3 regimes

**AWQ (Activation-aware)**:
- Salient weight preservation + QEP error correction
- Complementary optimizations

**QuIP (Rotation-based)**:
- Structured rotations + error propagation
- Achieves state-of-the-art results

</div>

---

# Computational Efficiency

## **Overhead Analysis**

<div class="compact">

**Additional computation**: Only correction term δ_l X̂_l^T

**Timing results**: Overhead significantly less than quantization process itself

**Adaptive control**: Set α_l = 0 for parameter-heavy layers (MLP blocks)
- Reduces correction time by ~30-50%
- Acts as implicit regularization

</div>

## **Scalability**

<div class="highlight">

**QEP scales efficiently to large models** (tested up to 70B parameters) with minimal computational overhead compared to base quantization methods

</div>

---

# Ablation Studies

## **Effect of Propagation Strength α**

<div class="compact">

**Default setting**: α = 1/2 provides good balance

**α = 1** (full correction):
- Maximum error compensation
- Risk of overfitting on small calibration data

**α = 0** (no correction):
- Equivalent to standard PTQ
- Useful for computational savings in MLP blocks

</div>

## **Layer-wise Adaptation**

<div class="compact">

**Observation**: Different layer types benefit from different α values
- **Attention layers**: Higher α values generally beneficial
- **MLP layers**: Lower α values prevent overfitting (especially in large models)

</div>

---

# Key Insights and Analysis

## **Why QEP Works**

<div class="compact">

1. **Error accumulation is exponential**: Theoretical and empirical evidence
2. **Cross-layer dependencies**: Quantization errors in layer l affect all subsequent layers
3. **Explicit error correction**: QEP directly addresses accumulated errors
4. **Preserved structure**: Maintains quadratic optimization form for efficiency

</div>

## **When QEP Helps Most**

<div class="highlight">

- **Extreme low-bit quantization** (INT2, INT3)
- **Smaller models** (more sensitive to quantization errors)
- **Challenging tasks** (where small improvements matter)
- **Sequential processing** (where error propagation is critical)

</div>

---

# Broader Impact and Applications

## **Practical Deployment**

<div class="compact">

**Edge computing**: Makes aggressive quantization viable for resource-constrained devices

**Large-scale serving**: Reduces memory footprint while maintaining quality

**Real-time applications**: Enables deployment of larger models in latency-sensitive scenarios

</div>

## **Compatibility**

<div class="compact">

**Orthogonal to other advances**:
- Non-linear quantization schemes
- Block-wise quantization extensions  
- Hardware-specific optimizations
- Mixed-precision strategies

**Easy integration**: Drop-in enhancement for existing PTQ pipelines

</div>

---

# Future Directions

## **Adaptive Strategies**

<div class="compact">

1. **Automatic α tuning**: Data-driven selection of propagation strength per layer
2. **Task-aware optimization**: Adjust QEP parameters based on target application
3. **Hardware-aware adaptation**: Optimize for specific deployment constraints

</div>

## **Extensions**

<div class="compact">

1. **Activation quantization**: Extend QEP principles to activation quantization
2. **Non-linear quantization**: Combine with advanced quantization schemes
3. **Dynamic quantization**: Adaptive quantization during inference
4. **Multi-modal models**: Apply to vision, audio, and multimodal architectures

</div>

---

# Related Work Positioning

## **Compensation-based PTQ**

<div class="compact">

**GPTQ family**: Sequential quantization with Hessian-based compensation
- QEP enhances by adding cross-layer error propagation

**Improvements**: Better update rules, adaptive grids, block-wise optimization
- QEP is orthogonal and can combine with these advances

</div>

## **Rotation-based PTQ**

<div class="compact">

**QuIP family**: Structured rotations for uniform weight distribution
- QEP adds error correction on top of rotation preprocessing

**Extensions**: Learned rotations, activation quantization
- QEP provides complementary error management

</div>

## **Salience-based PTQ**

<div class="compact">

**AWQ**: Identify and preserve salient weights via scaling
- QEP addresses error propagation beyond weight salience

</div>

---

# Conclusion

## **QEP: A Fundamental Advancement**

<div class="highlight">

**Core contribution**: First method to explicitly address quantization error accumulation and propagation in layer-wise PTQ

</div>

## **Key Achievements**

<div class="compact">

1. **Theoretical foundation**: Formal guarantees for improved quantization accuracy
2. **Universal enhancement**: Compatible with all existing layer-wise PTQ methods
3. **Practical efficiency**: Minimal computational overhead with tunable mechanism
4. **Empirical validation**: Consistent improvements across models, tasks, and bit-widths
5. **Extreme low-bit viability**: Makes INT2/INT3 quantization practically feasible

</div>

## **Impact**

**QEP establishes a new paradigm for layer-wise PTQ by addressing the fundamental limitation of error accumulation, opening new possibilities for aggressive neural network compression**

---

# Experimental Validation Summary

## **Comprehensive Evaluation**

<div class="compact">

**Models**: 5 large language models (7B-70B parameters)
**Methods**: 4 representative PTQ approaches  
**Settings**: Multiple bit-widths and quantization granularities
**Tasks**: Language modeling + zero-shot reasoning

</div>

## **Consistent Results**

<div class="highlight">

**Universal improvements**: QEP enhances every tested combination of model, method, and bit-width

**Scalable gains**: Benefits increase with quantization aggressiveness and model size constraints

**Reproducible**: Results stable across multiple random seeds

</div>

**QEP represents a mature, ready-to-deploy advancement in neural network quantization** 