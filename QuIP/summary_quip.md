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
    border-radius: 4px;
    padding: 1em;
    margin: 0.5em 0;
    font-family: 'Courier New', monospace;
  }
  .highlight {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 1em;
    border-radius: 8px;
    margin: 1em 0;
    text-align: center;
    font-weight: bold;
  }
  .center {
    text-align: center;
    margin: 1em 0;
  }
  .blue { color: #2563eb; }
  .red { color: #dc2626; }
  .green { color: #059669; }
---

# 🎯 QuIP: 2-Bit Quantization of LLMs With Guarantees

**Authors**: Cornell University Team  
**Venue**: NeurIPS 2023  
**Problem**: Enabling viable 2-bit quantization for Large Language Models  
**Solution**: Quantization with Incoherence Processing  

<div class="highlight">First LLM quantization method to achieve viable 2-bit results with theoretical guarantees</div>

---

# 🔍 Motivation: The Quest for Extreme Compression

## The Challenge of 2-Bit Quantization
- **LLMs require massive memory** (billions of parameters)
- **Standard PTQ methods fail** at extreme compression
- **2-bit quantization previously infeasible** for practical use

## Key Insight: Incoherence Matters
> *"Quantization benefits from **incoherent** weight and Hessian matrices"*

**Incoherent matrices have:**
- Weights even in magnitude  
- Important rounding directions unaligned with coordinate axes
- Better outlier distribution properties

<div class="highlight">Incoherence = Principled outlier reduction</div>

---

# 💡 Core Innovation: Quantization with Incoherence Processing

## Two-Step QuIP Framework

<div class="two-columns">
<div>

### Step 1: LDLQ Adaptive Rounding
- Optimal adaptive rounding procedure
- Minimizes quadratic proxy objective
- Uses LDL decomposition of Hessian
- **Provably optimal** in its class

</div>
<div>

### Step 2: Incoherence Processing  
- Pre/post-processing with orthogonal matrices
- Ensures weight and Hessian incoherence
- Uses Kronecker product structure
- **Efficient implementation** via factorization

</div>
</div>

## Theoretical Foundation
**First theoretical analysis for LLM-scale quantization algorithm**

---

# 🛠️ Method: LDLQ Adaptive Rounding

**Adaptive Rounding Objective**<div class="formula">
$$\ell(\hat{W}) = \mathbb{E}_x\left[ \|\left(\hat{W} - W\right) x\|^2 \right] = \text{tr}\left(\left(\hat{W} - W\right) H \left(\hat{W} - W\right)^T\right)$$
</div>

**Linear Feedback Framework**<div class="formula">
$$\hat{W} = \mathcal{Q}\left( W + \left(W - \hat{W}\right) U\right)$$
</div>
Where U is strictly upper-triangular feedback matrix

**LDL Decomposition Solution**<div class="formula">
$$H = \left(\tilde{U} + I\right) D \left(\tilde{U} + I\right)^T$$
</div>

**LDLQ sets U = Ũ from LDL decomposition of H**

---

# ⚙️ Algorithm: Incoherence Processing

<div class="two-columns">
<div>

## Pre-Processing (Algorithm 1)
**Input**: Weights W, Hessian H, bit-width b
1. **Sample random orthogonal matrices** U, V (seeded)
2. **Diagonal rescaling** using weight and Hessian statistics  
3. **Apply incoherence**: W̃ ← UWV^T, H̃ ← VHV^T
4. **Reduced quantization range** due to incoherence
5. **Scale to [0, 2^b-1]** for quantization

</div>
<div>

## Post-Processing (Algorithm 2)  
**Input**: Quantized weights, scaling factors
1. **Revert quantization scaling**
2. **Revert incoherence**: W ← U^T W̃ V  
3. **Revert diagonal rescaling**

**Key Property**: Preserves quadratic form tr(WHW^T)

</div>
</div>

---

# 🔬 Theoretical Analysis: Optimality Guarantees

**For rounding methods with linear feedback U = f(H):**<div class="formula">
$$\mathcal{L}_{\text{worst}}(\text{LDLQ}, H) \leq \mathcal{L}_{\text{worst}}(\text{Algorithm}, H)$$
$$\mathcal{L}_{\text{avg}}(\text{LDLQ}, H) \leq \mathcal{L}_{\text{avg}}(\text{Algorithm}, H)$$
</div>

## Incoherence Concentration
**Random orthogonal multiplication makes matrices μ-incoherent:**

<div class="two-columns">
<div>

**For Hessian H:**
$$\mu_H = \tilde{\mathcal{O}}\left(\frac{\log n}{n}\right)$$

**For Weights W:**
$$\mu_W = \tilde{\mathcal{O}}\left(\frac{\log n}{n}\right)$$


</div>

<div>

**Efficient Kronecker Structure:**
- **Factorization**: U = U_L ⊗ U_R
- **Complexity**: O(n(p + q)) vs O(n²)
- **Practical for large matrices**

</div>
</div>

---

# 📊 Results: First Viable 2-Bit LLM Quantization

## Main Performance Comparison

<div class="two-columns">
<div>

### OPT Models (2-bit Results)
| Model | OPTQ | QuIP (Ours) |
|-------|------|-------------|
| 125M | Fails | Works |
| 1.3B | Fails | **11.48** WikiText2 |
| 6.7B | Fails | Better |
| 30B | **71.70** | **11.48** |

</div>
<div>

### LLaMA-2 70B Results
| Bits | OPTQ WikiText2 | QuIP WikiText2 |
|------|----------------|----------------|
| 4 | 3.596 | **3.531** |
| 3 | 4.907 | **3.853** |
| 2 | **123.908** | **6.326** |

</div>
</div>

## Key Findings
- **First viable 2-bit quantization** for LLMs
- **Performance improves with model size** (>2B parameters)
- **Step-function improvement** at 2 bits with incoherence processing

---

# 🔍 Ablation Studies: Understanding QuIP Components

<div class="two-columns">
<div>

## Incoherence Processing Impact
**OPT-30B, 2-bit WikiText2 perplexity:**
- **OPTQ baseline**: 71.70
- **QuIP (LDLQ + IncP)**: 11.48
- **Near + IncP**: 12.04
- **Greedy + IncP**: 11.59

**Incoherence helps ALL quantizers**

</div>
<div>

## Sub-Component Analysis  
**OPT-350M ablation:**
| Component | Perplexity |
|-----------|------------|
| Rescale only | 24.30 |
| Incoherence only | 24.32 |
| Rescale + Incoherence | 24.05 |
| **Full QuIP** | **23.89** |

</div>
</div>

## Theoretical Validation
- **tr(D)/tr(H) ≤ 0.65** across OPT models
- Confirms non-trivial optimality gap for LDLQ
- Theory matches empirical performance

---

# ⚡ Efficiency & System Implementation

<div class="two-columns">
<div>

## Computational Efficiency
**Kronecker Product Factorization:**
- n = p × q factorization
- U = U_L ⊗ U_R structure
- **O(n(p + q))** vs O(n²) operations
- **Asymptotically non-dominant** preprocessing

## Memory & Storage
- **Random matrices from seeds** (minimal storage)
- **Orthogonal transformations** preserve structure
- **Block-wise processing** for large models

</div>
<div>

## Inference Overhead
**Throughput Comparison:**
- **Similar speed to OPTQ** implementation
- **Efficient orthogonal multiplication**
- **No significant runtime penalty**

## Practical Deployment
- **Standard GPU memory requirements**
- **C4 calibration dataset** (128 samples)
- **One Transformer block at a time**

</div>
</div>

<div class="highlight">First practical 2-bit quantization with theoretical guarantees</div>

---

# 📈 Model Size Scaling Analysis

## Performance vs. Model Size Trends

<div class="two-columns">
<div>

### Small Models (< 1B)
- **2-bit challenging** but feasible
- **3-bit very competitive**
- **QuIP advantage clear**

### Medium Models (1-10B)  
- **2-bit becomes viable**
- **Gap to full precision shrinks**
- **Significant memory savings**

</div>
<div>

### Large Models (> 10B)
- **2-bit approaches 4-bit quality**
- **Minimal gap to full precision**
- **Practical deployment ready**

### Scaling Insight
> *"As model size increases, 2-bit quantization quality improves"*

</div>
</div>



---

# 🎯 Technical Deep Dive: Why Incoherence Works


<div class="two-columns">
<div>

### Coherent (Bad) Matrices
- **Large entries concentrated** in few directions
- **Quantization range dominated** by outliers
- **Poor bit utilization** for most values

### Incoherent (Good) Matrices  
- **Even magnitude distribution**
- **No dominant directions** for rounding
- **Optimal quantization range** utilization

</div>
<div>

**Random Orthogonal Effect**
$$\tilde{H} \leftarrow V H V^T$$
$$\tilde{W} \leftarrow U W V^T$$

**Properties:**
- Eigenvectors become random unit vectors
- Entries concentrate around n^(-1/2)
- Preserves spectral properties

</div>
</div>

## Connection to Matrix Concentration
- **Random matrix theory** principles
- **Concentration inequalities** for entries
- **High probability** incoherence guarantees

---

# 🏆 Key Contributions & Impact

## Technical Contributions

<div class="three-columns">
<div>

**Novel Framework**
- LDLQ optimal adaptive rounding
- Incoherence processing concept
- Theoretical analysis foundation

</div>
<div>

**Practical Breakthrough**
- First viable 2-bit LLM quantization
- Kronecker factorization efficiency
- Cross-method improvement

</div>
<div>

**Theoretical Rigor**
- Optimality guarantees  
- Concentration bounds
- Matrix incoherence analysis

</div>
</div>

<div class="two-columns">
<div>

## Empirical Achievements
- **2-bit quantization**: 6.32 vs 123.9 perplexity (LLaMA-2 70B)
- **Scalability**: Performance improves with model size
- **Generality**: Helps nearest, greedy, and adaptive rounding

</div>
<div>

## Industry Impact
- **Memory reduction**: 8× compression vs FP16
- **Deployment enablement**: Large models on smaller hardware
- **Research foundation**: Theoretical framework for future work

</div>
</div>

---

# 🔮 Future Directions & Extensions

## Theoretical Extensions

<div class="two-columns">
<div>

**Advanced Analysis**
- Tighter concentration bounds
- Non-asymptotic guarantees  
- Extension to other architectures
- Multi-bit theoretical analysis

**Algorithmic Improvements**
- Dynamic incoherence adaptation
- Task-specific processing
- Hardware-aware optimizations

</div>
<div>

**Broader Applications**
- Computer vision models
- Scientific computing
- Federated learning scenarios
- Edge deployment optimization

**System Integration**
- Custom hardware support
- Distributed inference
- Real-time applications
- Memory hierarchy optimization

</div>
</div>

---

# 🔍 Research Questions
- **Optimal factorization strategies** for different matrices
- **Adaptive bit allocation** across layers
- **Joint training-quantization** approaches

<div class="center green">

**QuIP establishes the theoretical foundation for extreme quantization**</div>

---

# 📝 Summary: QuIP's Transformative Impact

<div class="two-columns">
<div>

## Problem Solved
- **2-bit quantization infeasibility** for LLMs
- **Lack of theoretical understanding** in quantization
- **Outlier-dominated** weight distributions

## Solution Delivered
- **LDLQ adaptive rounding** with optimality guarantees
- **Incoherence processing** via orthogonal matrices
- **First practical 2-bit** LLM quantization

</div>
<div>

## Key Results
- **19× perplexity improvement** at 2-bit (LLaMA-2 70B)
- **Theoretical optimality** within algorithm class
- **Cross-method generalization** of improvements

## Lasting Impact
- **Theoretical foundation** for quantization research
- **Practical deployment** of large models
- **Industry standard** for extreme compression

</div>
</div>

<div class="center green">

**QuIP: The first theoretically-grounded approach to extreme LLM quantization**</div> 