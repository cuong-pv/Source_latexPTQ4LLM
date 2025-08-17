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

# 🔄 SpinQuant: LLM Quantization with Learned Rotations

**Authors**: Meta Research Team  
**Venue**: ICLR 2025  
**Problem**: Variance in random rotation performance for LLM quantization  
**Solution**: Learned rotation matrices optimized via Cayley SGD  

<div class="highlight">First method to learn optimal rotations for quantization performance</div>

---

# 🎯 Motivation: The Outlier Problem in LLM Quantization

**Traditional Quantization Formula**<div class="formula">
$$X_Q = \alpha \left\lfloor\frac{X_R - \beta}{\alpha}\right\rceil + \beta$$
</div>

## The Challenge
- **Outliers extend quantization range**
- **Fewer effective bits for normal values**  
- **Random rotations show 13-point performance variance**

<div class="two-columns">
<div>

**Before Rotation**
- Kurtosis κ > 200 (many outliers)
- Poor quantization quality

</div>
<div>

**After Rotation**  
- Kurtosis κ ≈ 3 (Gaussian-like)
- Reduced quantization error

</div>
</div>

---

# 🔍 Key Discovery: Random Rotation Performance Variance

## Experimental Finding
**LLaMA-2 7B (W4A4) across 100 random trials:**
- **Best random rotation**: High performance
- **Worst random rotation**: 13 points lower
- **Random Hadamard**: Better but still 6-point variance

## Research Question
> *"Is it possible to optimize rotations to maximize quantization benefit?"*

<div class="highlight">SpinQuant answers YES with learned rotation optimization</div>

---

# 💡 Core Innovation: Learned Rotation Framework

## Two SpinQuant Variants

<div class="two-columns">
<div>

### SpinQuant (R₁, R₂ only)
- **Shortcut rotation** (R₁)
- **Value-output rotation** (R₂)  
- **Mergeable into weights**
- **No inference overhead**

</div>
<div>

### SpinQuant₍ₕₐd₎ (All rotations)
- **All above rotations**
- **Online Hadamard** (R₃, R₄)
- **For extreme quantization**
- **8% latency overhead**

</div>
</div>

## Rotation Invariance Property
<div class="formula">
Full-precision network output remains unchanged regardless of rotation choice
</div>

---

# 🛠️ Method: Rotation Parameterization

## Detailed Rotation Formulations

<div class="two-columns">
<div>

### R₁: Residual Path Rotation
**Mathematical Form:**<div class="formula">
$$X' = X \cdot R_1^T$$
$$W_{attn}' = R_1 \cdot W_{attn}$$
$$W_{ffn}' = R_1 \cdot W_{ffn}$$
</div>

- **Shape**: R₁ ∈ ℝ^(d×d) where d is model dimension
- **Constraint**: R₁R₁ᵀ = I (orthogonal)
- **Mergeable**: Zero inference overhead

</div>
<div>

### R₂: Attention Block Rotation  
**Head-wise Formulation:**<div class="formula">
$$V_h' = V_h \cdot R_{2,h}^T \text{ for head } h$$
$$W_{o,h}' = R_{2,h} \cdot W_{o,h}$$
</div>

- **Shape**: R₂,h ∈ ℝ^(d_head×d_head)
- **Per-layer**: Independent R₂⁽ˡ⁾ for each layer l
- **Constraint**: Orthogonal per head

</div>
</div>

---


<div class="two-columns">
<div>

### R₃: KV Cache Rotation
**Online Hadamard Transform:**<div class="formula">
$$K' = \text{Hadamard}(K), \quad V' = \text{Hadamard}(V)$$
$$\text{Attention}(Q, K', V') = \text{Hadamard}^{-1}(\text{softmax}(...))$$
</div>

- **Properties**: H⁻¹ = H/√n (normalized)
- **Complexity**: O(n log n) vs O(n²)

</div>
<div>

### R₄: FFN Rotation
**Feed-Forward Rotation:**<div class="formula">
$$\text{FFN}(x) = W_2 \cdot H \cdot \sigma(H \cdot W_1 \cdot x)$$
</div>

- **Bidirectional**: Rotate up & down projection
- **Effect**: Reduces down-projection outliers
- **Implementation**: Fast Walsh-Hadamard

</div>
</div>

Given that $R_3$ and $R_4$ are online rotation operations, meaning they cannot be absorted into the weight matrix, we retain them as Hadamard transforms. 

**Reason** Hadamard transforms can be efficiently implemented without significant overhead.


---

## Mathematical Invariance Properties

**Fundamental Invariance**<div class="formula">
$$\text{Output}_{FP} = f(X, W) = f(XR^T, RW) \text{ for orthogonal } R$$
</div>

**Attention Mechanism Invariance**<div class="formula">
$$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V = \text{Attn}(Q, K, VR^T)R$$
</div>

**Layer Normalization Compatibility**<div class="formula">
$$\text{LayerNorm}(XR^T) \approx \text{LayerNorm}(X)R^T \text{ when } X \text{ is centered}$$
</div>

---

## Optimization Constraints
Constraints<div class="formula">
$$R_i \in \text{St}(d_i, d_i) = \{R \in \mathbb{R}^{d_i \times d_i} : R^T R = I\}$$
</div>

**Stiefel Manifold Properties**:
- **Closed under multiplication**: R₁R₂ ∈ St(d,d)
- **Tangent space**: {A ∈ ℝ^(d×d) : A + Aᵀ = 0}
- **Geodesic distance**: Well-defined shortest paths

---

# ⚙️ Algorithm: Cayley SGD Optimization

**Optimization Objective**<div class="formula">
$$\arg\min_{R \in \mathcal{M}} \mathcal{L}_Q(R_1, R_2 | W, X)$$
</div>
Where 𝓜 is the Stiefel manifold (orthonormal matrices)

**Cayley SGD Update Rule**<div class="formula">
$$R' = \left(I - \frac{\alpha}{2}Y\right)^{-1} \left(I + \frac{\alpha}{2}Y \right) R$$
</div>

**Gradient Projection**
$$Y = \hat{G} - \hat{G}^T, \quad \hat{G} := GR^T - \frac{1}{2}RR^TGR^T$$

**Key Properties**: Maintains orthonormality, ~2× computation overhead

---

# 🔧 Detailed Optimization Formulation

## Loss Function Design

**Primary Objective**<div class="formula">
$$\mathcal{L}_Q(R_1, R_2) = \sum_{i=1}^N \ell(\text{model}(x_i; W_Q, R_1, R_2), y_i)$$
</div>

Where W_Q represents quantized weights and ℓ is cross-entropy loss.

**Practical Implementation**<div class="formula">
$$\mathcal{L}_{\text{MSE}}(R) = \frac{1}{N} \sum_{i=1}^N \|f(x_i; W_{FP}) - f(x_i; W_Q, R)\|_2^2$$
</div>

---

## Gradient Computation on Stiefel Manifold

<div class="two-columns">
<div>

**Euclidean Gradient**<div class="formula">
$$G = \frac{\partial \mathcal{L}}{\partial R}$$
</div>

**Riemannian Gradient**<div class="formula">
$$\text{grad} f(R) = P_R(G) = G - RG^TR$$
</div>

</div>
<div>

**Cayley Transform**<div class="formula">
$$\text{Cay}(A) = (I - \frac{A}{2})^{-1}(I + \frac{A}{2})$$
</div>

**Update Step**<div class="formula">
$$R_{t+1} = \text{Cay}(\alpha Y_t) R_t$$
</div>

</div>
</div>

**Sequential Strategy**:
1. Optimize R₁ with fixed random R₂
2. Optimize R₂ with learned R₁  
3. Joint fine-tuning (optional)

**Convergence**: Typically 50-100 iterations sufficient

---

# 🔄 Comparison: OSTQuant's Orthogonal & Scaling Transformations

## QSUR: Quantization Space Utilization Rate

**OSTQuant introduces a novel metric for quantization difficulty:**<div class="formula">
$$\text{QSUR}_X = \frac{V_X}{V_{S_X}}$$
</div>

Where:
- **V_X**: Data hypervolume (based on covariance eigenvalues)
- **V_{S_X}**: Quantization space volume
- **Higher QSUR** correlates with better quantization performance

## Optimal Transformation Theory

**Mathematical Foundation:**<div class="formula">
$$T_{optimal} = c \cdot \Lambda^{-1/2} Q^T$$
</div>

Where:
- **Λ**: Diagonal matrix of covariance eigenvalues
- **Q**: Orthogonal matrix of eigenvectors  
- **c**: Arbitrary scaling constant

<div class="two-columns">
<div>

### Learnable Equivalent Pairs
**OSTQuant Decomposition:**<div class="formula">
$$T = \Lambda O$$
$$y = \mathcal{Q}(x W_1 \Lambda O) \mathcal{Q}(\Lambda^{-1} O^T W_2)$$
</div>

**Components:**
- **Λ**: Learnable diagonal scaling matrix
- **O**: Learnable orthogonal matrix
- **Equivalence preserved** through inverse operations

</div>
<div>

### Two-Level Optimization
**Inter-Block Learning:**
- Global orthogonal transformation R_res
- Scaling matrices for normalization layers
- Residual path propagation

**Intra-Block Learning:**
- Head-wise transformations
- Value & output projection optimization
- FFN layer scaling adjustments

</div>
</div>

## Detailed Transformation Formulations

### Inter-Block Global Transformations

**Residual Path Orthogonal Transformation:**<div class="formula">
$$X_{res}^{(i)} = X^{(i)} R_{res}^T$$
$$W_{proj}^{(i)} = R_{res} W_{proj}^{(i)}$$
</div>

**Normalization Layer Scaling:**<div class="formula">
$$\text{RMSNorm}(X S_i) = \frac{X S_i}{\sqrt{\text{mean}((X S_i)^2)}} \cdot \gamma_i$$
</div>

Where **S_i** are learnable diagonal scaling matrices absorbed into RMSNorm weights.

### Intra-Block Head-wise Transformations

**Multi-Head Attention (per head h):**<div class="formula">
$$Y^h = P^h \cdot X^h \cdot (W_v^h R_{ov}^h S_{ov}^h) \cdot ((S_{ov}^h)^{-1} (R_{ov}^h)^T W_o^h)$$
</div>

**Query-Key Scaling:**<div class="formula">
$$Q^h = X^h W_q^h S_{qk}^h, \quad K^h = X^h W_k^h S_{qk}^h$$
</div>

**Key Cache Quantization:**<div class="formula">
$$K_{cached} = \text{Hadamard}(K^h \text{ after scaling})$$
</div>

### FFN Transformation Strategy

**Up-Down Projection Scaling:**<div class="formula">
$$\text{FFN}(x) = (x W_{up} S_{up}) W_{down} S_{down}^{-1}$$
</div>

Where scaling matrices **S_up** and **S_down** optimize intermediate activation distributions.

## KL-Top Loss for Limited Calibration Data

**Problem with Standard Cross-Entropy:**<div class="formula">
$$\mathcal{L}_{CE} = -\log p(y_{true})$$
</div>
Focuses only on single label, risky with small calibration sets.

**KL-Top Solution:**<div class="formula">
$$\mathcal{L}_{KL\text{-}Top} = \sum_{i \in \text{top-k}} z_i \log\left(\frac{z_i}{\hat{z}_i}\right)$$
</div>

Where **top-k** selects highest probability tokens (k=1000), capturing richer semantic information while avoiding long-tail noise.

## SpinQuant vs OSTQuant: Key Differences

<div class="two-columns">
<div>

### SpinQuant Approach
**Focus**: Pure rotation learning
- **R₁, R₂**: Learnable orthogonal matrices
- **R₃, R₄**: Fixed Hadamard transforms
- **Optimization**: Cayley SGD on Stiefel manifold
- **Theory**: Rotation invariance preservation

**Advantages**:
- Simpler parameter space (orthogonal only)
- Strong theoretical foundation
- Proven variance reduction
- Architecture-agnostic

</div>
<div>

### OSTQuant Approach  
**Focus**: Combined orthogonal + scaling
- **Λ**: Learnable diagonal scaling matrices
- **O**: Learnable orthogonal matrices
- **Optimization**: RiemannAdam optimizer
- **Theory**: QSUR-guided transformation design

**Advantages**:
- Quantitative difficulty metric (QSUR)
- Addresses both eigenvalues & eigenvectors
- Global optimization capability
- Better distribution fitting

</div>
</div>

### Mathematical Comparison

**SpinQuant Transformation:**<div class="formula">
$$X' = XR^T, \quad W' = RW$$
</div>

**OSTQuant Transformation:**<div class="formula">
$$X' = X\Lambda O, \quad W' = (\Lambda O)^{-1}W = O^T\Lambda^{-1}W$$
</div>

**Key Insight**: OSTQuant's scaling component **Λ** allows eigenvalue adjustment, while SpinQuant focuses purely on eigenvector (rotation) optimization.

---

# 📊 Results: SOTA Performance Across Models

## Main Results Summary

<div class="two-columns">
<div>

### W4A8KV8 (SpinQuant)
| Model | Method | Gap to FP |
|-------|--------|-----------|
| Mistral-7B | GPTQ | 12.1 |
| Mistral-7B | **SpinQuant** | **1.6** |
| LLaMA-3 8B | GPTQ | 5.1 |
| LLaMA-3 8B | **SpinQuant** | **1.0** |

</div>
<div>

### W4A4KV4 (SpinQuantₕₐd)
| Model | LLM-QAT | SpinQuantₕₐd |
|-------|---------|--------------|
| LLaMA-2 7B | 22.0 gap | **2.9 gap** |
| LLaMA-2 13B | 27.8 gap | **1.4 gap** |
| LLaMA-2 70B | - | **1.7 gap** |

</div>
</div>

## Performance vs. Prior Art
- **19.1 points** better than LLM-QAT
- **25.0 points** better than SmoothQuant  
- **Up to 45.1%** relative improvement over QuaRot

---

# 🔬 Ablation Studies: Understanding SpinQuant

<div class="two-columns">
<div>

## Learned vs Random Rotation
**Mistral-7B W4A4KV4:**
- Random Hadamard: 48.3
- **SpinQuantₕₐd: 64.0** (+15.7)

## Rotation Type Analysis
- Hadamard initialization ≈ FP initialization
- **Post-optimization**: Choice matters less
- Robust to initialization type

</div>
<div>

## GPTQ Compatibility  
**Strategy**: Optimize rotation for activation quantization, use GPTQ for weights
- Better specialization of methods
- Superior W4A4 performance

## Speed Analysis (LLaMA-3 8B)
- W16A16: 100% baseline
- W4A8: ~300% speedup
- SpinQuantₕₐd: +8% overhead

</div>
</div>

<div class="highlight">Learned rotations consistently outperform random rotations</div>

---

# 📈 Comparison with QuaRot

## Key Advantages over QuaRot

<div class="two-columns">
<div>

### Architecture Simplicity
- **SpinQuant**: Replace weights only
- **QuaRot**: Modify architecture + kernels
- **SpinQuant**: 2 Hadamard/block  
- **QuaRot**: 4 Hadamard/block

### Performance Consistency
- **QuaRot**: High variance (28-33 point drops)
- **SpinQuant**: Stable across configurations

</div>
<div>

### Empirical Results
| Model | QuaRot | SpinQuant | Gain |
|-------|--------|-----------|------|
| LLaMA-2 7B | - | 64.0 | +2.0 |
| LLaMA-3 8B | - | - | +28.6 |

### Implementation Benefits  
- **Simpler deployment**
- **Lower computational overhead**
- **Better hardware compatibility**

</div>
</div>

---

# 🎯 Technical Deep Dive: Why Rotation Works

## Intuitive Understanding (2D Example)

<div class="two-columns">
<div>

### Before Rotation
- x₁ dominates quantization range
- x₂ gets poor precision
- Uneven distribution utilization

### After Optimal Rotation
- Equal axis utilization
- Maximized information entropy
- Better quantization efficiency

</div>
<div>

### Mathematical Insight
**45° rotation in 2D maximizes evenness**

**3D Example**: [2, 0.5, 0.5] → [1, 1, 1.414]

### Research Questions
- Closed-form optimal rotation?
- Theory vs. empirical performance?
- Distribution-aware rotations?

</div>
</div>

<div class="center blue">

**Rotation redistributes magnitude for optimal quantization**</div>

---

# ⚡ Efficiency & System Implementation

<div class="two-columns">
<div>

## Training Efficiency
**Optimization Time:**
- LLaMA-3 1B/3B/8B: 13/18/30 min
- LLaMA-2 7B/13B: 25/30 min  
- LLaMA-2 70B: 3.5 hours
- Mistral-7B: 16 min

**Setup**: 800 samples, 100 iterations

</div>
<div>

## Inference Efficiency
**SpinQuant (mergeable)**:
- Zero runtime overhead
- Standard weight replacement
- No architecture changes

**SpinQuantₕₐd (online)**:
- Fast Hadamard transforms
- 8% latency increase
- 3× speedup vs FP16

</div>
</div>

<div class="highlight">Minimal training cost with significant quantization improvements</div>

---

# 🏆 Key Contributions & Impact

## Technical Contributions

<div class="three-columns">
<div>

**Novel Framework**
- First learned rotation method
- Cayley SGD on Stiefel manifold
- Rotation invariance preservation

</div>
<div>

**Performance Breakthrough**
- Up to 13-point variance reduction
- SOTA extreme quantization (W4A4KV4)
- Consistent across 7 models

</div>
<div>

**Practical Impact**
- Simple deployment pipeline
- Hardware-friendly implementation
- Industry-ready solution

</div>
</div>

## Empirical Achievements
- **W4A4KV4**: 2.9-point gap to full precision (vs 22.0 for LLM-QAT)
- **W4A8**: Comparable to weight-only SOTA methods
- **Robustness**: Stable performance across models and settings

---

# 🔮 Future Directions & Extensions

## Theoretical Extensions

<div class="two-columns">
<div>

**Mathematical Analysis**
- Closed-form optimal rotations
- Distribution-aware rotation design
- Theoretical quantization bounds
- Generalization to other architectures

</div>
<div>

**Algorithmic Improvements**
- Dynamic rotation scheduling
- Layer-wise rotation strategies
- Multi-objective optimization
- Hardware-specific adaptations

</div>
</div>

## Application Domains
- **Vision Transformers**: Extend to computer vision
- **Multimodal Models**: Cross-modal quantization
- **Edge Deployment**: Ultra-low bit scenarios
- **Real-time Systems**: Latency-critical applications

<div class="center green">

**SpinQuant opens new research directions in learned quantization**</div>

---

# 📝 Summary: SpinQuant Impact

<div class="two-columns">
<div>

## Problem Solved
- **Random rotation variance** in LLM quantization
- **Suboptimal performance** with standard methods
- **Lack of principled rotation** optimization

</div>
<div>

## Solution Delivered  
- **Learned rotation matrices** via Cayley SGD
- **Two practical variants** for different scenarios
- **SOTA performance** across extreme quantization settings

</div>
</div>

## Key Results
- **2.9-point gap** to full precision (W4A4KV4)
- **19.1-point improvement** over LLM-QAT
- **Consistent performance** across 7 LLM models

<div class="center green">

**SpinQuant: The first principled approach to rotation learning for quantization**</div> 