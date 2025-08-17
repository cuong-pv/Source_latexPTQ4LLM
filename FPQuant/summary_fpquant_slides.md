---
marp: true
theme: default
class: lead
paginate: true
backgroundColor: #f9f9f9
style: |
    section {
      background: linear-gradient(135deg, #f9f9f9 0%, #e8f5e8 100%);
      color: #333;
      font-family: 'Arial', sans-serif;
      padding: 40px;
    }
    h1, h2 {
      color: #1976d2;
      text-align: center;
    }
    h1 {
      font-size: 2.2em;
      margin-bottom: 30px;
    }
    h2 {
      font-size: 1.8em;
      margin-bottom: 25px;
    }
    .highlight {
      background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
      padding: 2px;
      border-radius: 5px;
      margin: 5px 0;
      border-left: 5px solid #1976d2;
    }
    .formula-box {
      background: #fff3e0;
      padding: 15px;
      border-radius: 8px;
      border: 2px solid #ff9800;
      margin: 15px 0;
      font-family: 'Courier New', monospace;
    }
    .two-columns {
      display: flex;
      gap: 30px;
    }
    .two-columns > div {
      flex: 1;
    }
    .compact {
      font-size: 0.8em;
      line-height: 1.2;
    }
    .compact-small {
      font-size: 0.65em;
      line-height: 1.;
    }
    h1 { color: #1976d2; }
    h2 { color: #1976d2; }
    .author-info {
      font-size: 0.9em;
      text-align: center;
      margin-top: 20px;
      color: #666;
    }
    ul li {
      margin: 8px 0;
    }
    strong {
      color: #d32f2f;
    }
---

# 🚀 FPTQuant: Function-Preserving Transforms for LLM Quantization

<div class="author-info">
<strong>Authors:</strong> Boris van Breugel, Yelysei Bondarenko, Paul Whatmough, Markus Nagel<br/>
<strong>Affiliation:</strong> Qualcomm AI Research<br/>
<strong>Venue:</strong> NeurIPS 2025
</div>

---

## 🎯 Problem: Quantization Challenges in LLMs

<div class="highlight">

**Core Challenge:** Outliers in transformer weights, activations, and key-value data make quantization difficult due to the range-precision trade-off.

</div>

<div class="compact-small">

**Quantization Dilemma:**
- **Range vs. Precision Trade-off:**
  - Increase range → Lose precision around zero (high density region)
  - Maintain precision → Must clip outliers
  - Both options impact model performance

**Traditional Solutions' Limitations:**
- Existing methods often require custom kernels
- Add significant overhead during inference
- Don't fully address the outlier problem
- Limited by hardware constraints

</div>

---

## 🔧 Overview: Function-Preserving Transforms (FPTs)

<div class="compact-small">
<div class="highlight">

**Key Innovation:** Four novel, lightweight, and expressive function-preserving transforms that maintain model function while making distributions more quantization-friendly.

</div>

**Desired FPT Properties:**
1. **Function-preservation:** No output change without quantization
2. **Expressivity:** Continuous parametrization with sufficient degrees of freedom
3. **Compute Overhead:** Either mergeable into existing operations or negligible cost

**Four Novel FPTs:**
1. Mergeable pre-RoPE transform for queries and keys
2. Mergeable transform for values
3. Mergeable scaling transform within MLP block
4. Cheap, dynamic scaling transform

</div>

---

## 📊 Pre-RoPE Transform: Mathematical Foundation

<div class="formula-box">

**Theorem 1 (Pre-RoPE Commutativity):**
For N = d_head/2, with Rₙ ∈ O(2) and sₙ ∈ ℝ⁺:

$$T_k = \text{diag}(s) \cdot \text{diag}(\{R_n\}_{n=1}^N)$$
$$\bar{T}_k = \text{diag}(s^{-1}) \cdot \text{diag}(\{R_n\}_{n=1}^N)$$

**Commutativity Property:**
$$\text{RoPE}(T_k \cdot x) = T_k \cdot \text{RoPE}(x)$$

</div>

---

### Detailed Mathematical Construction

<div class="two-columns">
<div>

**Rotation Block Structure:**<div class="formula-box">
$$R_n = \begin{pmatrix} 
\cos\phi_n & -\sin\phi_n \\
\sin\phi_n & \cos\phi_n 
\end{pmatrix}$$
</div>

**Scaling Component:**<div class="formula-box">
$$s = (s_1, s_1, s_2, s_2, ..., s_N, s_N)$$
$$s_n > 0 \text{ ∀n}$$
</div>

</div>
<div>

**Complete Transform:**<div class="formula-box">
$$T_k^{(h)} = \text{diag}(s^{(h)}) \cdot \begin{pmatrix}
R_1^{(h)} & & \\
& \ddots & \\
& & R_N^{(h)}
\end{pmatrix}$$
</div>

**Per-Head Independence:**
- Each head h has independent {φₙ⁽ʰ⁾, sₙ⁽ʰ⁾}
- Total parameters: H × N × 3 (2 rotation + 1 scale per block)

</div>
</div>

---

### Implementation Strategy

<div class="formula-box">

**Query-Key Application:**
$$Q^{(h)} = \text{RoPE}(X W_q^{(h)} T_k^{(h)})$$
$$K^{(h)} = \text{RoPE}(X W_k^{(h)} T_k^{(h)})$$

**Weight Merging (Zero Overhead):**
$$W_q^{(h),new} = W_q^{(h)} T_k^{(h)}, \quad W_k^{(h),new} = W_k^{(h)} T_k^{(h)}$$

</div>

---

## 🎯 Multihead Value Transform: Detailed Formulation

### Mathematical Foundation

<div class="formula-box">

**Block-Diagonal Structure:**
$$T_v = \text{diag}(\{T_v^{(h)}\}_{h=1}^H), \quad \bar{T}_v = \text{diag}(\{(T_v^{(h)})^{-1}\}_{h=1}^H)$$

**Per-Head Transform:**
$$T_v^{(h)} \in \mathbb{R}^{d_{head} \times d_{head}}, \quad \text{invertible}$$

</div>

---

### Attention Mechanism Preservation

<div class="two-columns">
<div>

**Value Computation:**<div class="formula-box">
$$V^{(h)} = X W_v^{(h)} T_v^{(h)}$$
</div>

**Output Projection:**<div class="formula-box">
$$O^{(h)} = \text{Attn}^{(h)} \cdot V^{(h)} \cdot (T_v^{(h)})^{-1} W_o^{(h)}$$
</div>

</div>
<div>

**Equivalence Proof:**<div class="formula-box">
$$O^{(h)} = \text{Attn}^{(h)} \cdot (X W_v^{(h)} T_v^{(h)}) \cdot (T_v^{(h)})^{-1} W_o^{(h)}$$
$$= \text{Attn}^{(h)} \cdot X W_v^{(h)} W_o^{(h)}$$
</div>

**Weight Fusion:**<div class="formula-box">
$$W_v^{(h),new} = W_v^{(h)} T_v^{(h)}$$
$$W_o^{(h),new} = (T_v^{(h)})^{-1} W_o^{(h)}$$
</div>

</div>
</div>

---

### Transform Parameterization Options

<div class="formula-box">

**Option 1 - General Linear:**
$$T_v^{(h)} = \text{arbitrary invertible matrix}$$
Parameters: H × d_{head}² 

**Option 2 - Diagonal Scaling:**
$$T_v^{(h)} = \text{diag}(\sigma_1^{(h)}, ..., \sigma_{d_{head}}^{(h)})$$
Parameters: H × d_{head}

**Option 3 - Orthogonal + Scaling:**
$$T_v^{(h)} = \text{diag}(s^{(h)}) \cdot R^{(h)}, \quad R^{(h)} \in O(d_{head})$$

</div>

---

## ⚡ Pseudodynamic Residual Scaling: Mathematical Framework

### Problem Analysis

<div class="formula-box">

**Residual Stream Instability:**
For layer n, the residual $Z_n = Z_{n-1} + F_n(Z_{n-1})$ exhibits:
- **Per-token variance**: $||Z_n^{(i)}||₂$ varies drastically across tokens i
- **Quantization challenge**: Wide dynamic range requires many bits
- **Propagation issue**: Unnormalized residuals affect downstream layers

</div>

---

### Dynamic Scaling Solution

<div class="two-columns">
<div>

**Recursive Scaling Definition:**<div class="formula-box">
$$S_0 = \mathbf{1}, \quad \tilde{Z}_0 = X_1$$
$$S_n = S_{n-1} \oslash ||\tilde{Z}_{n-1}||_{\text{rms}}$$
$$\tilde{Z}_n = (Z_{n-1} + F_n(Z_{n-1})) \odot S_n$$
</div>

**RMS Norm Integration:**<div class="formula-box">
$$\text{RMSNorm}(\tilde{Z}_n) = \frac{\tilde{Z}_n}{\sqrt{\text{mean}(\tilde{Z}_n^2)}} \gamma$$
</div>

</div>
<div>

**Commutativity Exploitation:**<div class="formula-box">
$$\text{Linear}(x \odot s) = \text{Linear}(x) \odot s$$
$$\text{RMSNorm}(x \odot s) = \text{RMSNorm}(x) \odot \frac{s}{||s||_{\text{rms}}}$$
</div>

**Function Preservation:**<div class="formula-box">
$$F_n(\tilde{Z}_{n-1}) \odot S_n^{-1} = F_n(Z_{n-1})$$
</div>

</div>
</div>

---

### Implementation Details

<div class="formula-box">

**Per-Token Scaling Computation:**
$$s_n^{(i)} = s_{n-1}^{(i)} / ||\tilde{z}_{n-1}^{(i)}||_2 \quad \text{for token i}$$

**Residual Update:**
$$\tilde{z}_n^{(i)} = (z_{n-1}^{(i)} + f_n(z_{n-1}^{(i)})) \cdot s_n^{(i)}$$

**Cost Analysis:**
- **Per-token norm computation**: O(d) per layer
- **Element-wise multiplication**: O(d) per layer  
- **Total overhead**: ~1% of standard transformer computation

</div>

---

### Theoretical Justification

<div class="formula-box">

**Quantization Range Reduction:**
Original range: [min(Z_n), max(Z_n)] → Scaled range: [min(Ṽ_n), max(Ṽ_n)]

**Variance Stabilization:**
$$\text{Var}(\tilde{Z}_n) \approx \text{constant across tokens}$$
vs.
$$\text{Var}(Z_n) \text{ varies by orders of magnitude}$$

</div>

---

## 🔄 Up Projection Scaling Transform: Mathematical Analysis

### Fundamental Mathematical Insight

<div class="formula-box">

**Non-Commutativity Problem:**
For general matrices A, B and element-wise operation ⊙:
$$(A \odot s) B \neq A (s \odot B) \text{ in general}$$

**Diagonal Matrix Exception:**
If D = diag(d₁, ..., dₙ) is diagonal:
$$(A \odot d) D = A (d \odot D) \text{ when dimensions align}$$

</div>

---

### FFN Block Transformation Strategy

<div class="two-columns">
<div>

**Standard FFN Computation:**<div class="formula-box">
$$\text{FFN}(x) = W_{\text{down}} \cdot \sigma(W_{\text{up}} x + b_{\text{up}}) + b_{\text{down}}$$
</div>

**Transformed FFN:**<div class="formula-box">
$$\text{FFN}'(x) = (W_{\text{down}} \odot s^{-1}) \cdot \sigma((W_{\text{up}} \odot s) x + b_{\text{up}})$$
</div>

</div>
<div>

**Equivalence Verification:**<div class="formula-box">
$$\text{FFN}'(x) = (W_{\text{down}} \odot s^{-1}) \cdot \sigma((W_{\text{up}} \odot s) x)$$
$$= W_{\text{down}} \cdot (\sigma((W_{\text{up}} \odot s) x) \odot s^{-1})$$
$$= W_{\text{down}} \cdot \sigma(W_{\text{up}} x) = \text{FFN}(x)$$
</div>

</div>
</div>

---

### Detailed Mathematical Formulation

<div class="formula-box">

**Scaling Vector Definition:**
$$s \in \mathbb{R}^{d_{\text{ffn}}}, \quad s_i > 0 \text{ ∀i}$$

**Up Projection Transformation:**
$$W_{\text{up}}^{\text{new}} = W_{\text{up}} \odot \mathbf{1}_{\text{seq}} s^T$$
where $\mathbf{1}_{\text{seq}}$ is all-ones vector of sequence length

**Down Projection Transformation:**
$$W_{\text{down}}^{\text{new}} = (s^{-1})^T \mathbf{1}_{\text{out}}^T \odot W_{\text{down}}$$

**Bias Handling:**
$$b_{\text{up}}^{\text{new}} = b_{\text{up}} \odot s, \quad b_{\text{down}}^{\text{new}} = b_{\text{down}}$$

</div>

---

### Optimization Objective

<div class="two-columns">
<div>

**Outlier Reduction Goal:**<div class="formula-box">
$$\min_s \|W_{\text{up}} \odot s\|_{\infty} + \lambda \|W_{\text{down}} \odot s^{-1}\|_{\infty}$$
</div>

**Activation Range Minimization:**<div class="formula-box">
$$\min_s \max_i |\sigma((W_{\text{up}} x)_i \cdot s_i)|$$
</div>

</div>
<div>

**Practical Implementation:**<div class="formula-box">
$$s_i = \sqrt{\frac{\max_j |W_{\text{down},ji}|}{\max_j |W_{\text{up},ij}|}}$$
</div>

**Adaptive Strategy:**
- Initialize with balanced scaling
- Gradient-based fine-tuning
- Constraint: $s_i \in [\epsilon, 1/\epsilon]$ for stability

</div>
</div>

---

### Computational Benefits Analysis

<div class="formula-box">

**Memory Overhead:** Zero (scales absorbed into weights)
**Computation Overhead:** Zero at inference
**Quantization Improvement:** 
- Reduces activation outliers by factor α
- Enables aggressive quantization without clipping
- Maintains full precision accuracy

**Hardware Compatibility:** Standard integer arithmetic, no special kernels

</div>

---

## 🛠️ Comprehensive Transform Framework


<div class="two-columns">
<div>

**Residual Rotation Transform ($T^r$):**<div class="formula-box">
$$T^r = R \in O(d), \quad \bar{T}^r = R^T$$
$$Z_n' = Z_n R, \quad W' = R^T W$$
</div>

**Properties:**
- Orthogonal matrix preserves norms
- Fully mergeable into weights
- Inspired by SpinQuant methodology
- Global residual stream transformation

</div>
<div>

**Hadamard Transform (T^d):**<div class="formula-box">
$$T^d = H_n, \quad H_n H_n = I$$
$$x' = H_n x, \quad W' = H_n W$$
</div>

**Properties:**
- Fast Walsh-Hadamard transform: O(n log n)
- Reduces correlation between channels
- Applied to down projection inputs
- Normalized: $H_n = \frac{1}{\sqrt{n}} \text{Hadamard}$

</div>
</div>

---

### Joint Optimization Framework

<div class="formula-box">

**Complete Transform Composition:**
$$\mathcal{T} = \{T_k, T_v, T_s, T_u, T^r, T^d\}$$

**Function Preservation Constraint:**
$$f(\mathcal{T}(x, W)) = f(x, W) \text{ for full precision}$$

**Optimization Objective:**
$$\min_{\mathcal{T}} \mathcal{L}_{\text{quant}}(Q(f(\mathcal{T}(x, W))), f(x, W)) + \lambda \mathcal{R}(\mathcal{T})$$

</div>


---

### Two-Stage Optimization Strategy

<div class="two-columns">
<div>

**Stage 1: Local Weight Optimization**<div class="formula-box">
$$\min_{T_i} \|W_i T_i\|_p^p \text{ for each transform } T_i$$
</div>

**Benefits:**
- Fast convergence per transform
- Directly targets outlier reduction
- No forward pass required
- Parallelizable across transforms

</div>
<div>

**Stage 2: End-to-End Distillation**<div class="formula-box">
$$\mathcal{L} = \|f_{\text{quant}}(x) - f_{\text{fp}}(x)\|_2^2$$
$$+ \alpha \text{KL}(p_{\text{quant}}, p_{\text{fp}})$$
</div>

**Benefits:**
- Accounts for quantization interactions
- Optimizes actual deployment objective
- Jointly refines all transforms
- Includes output distribution matching

</div>
</div>

---

### Mathematical Guarantees

<div class="formula-box">

**Theorem 2 (Function Preservation):**
For any FPT T with inverse $\bar{T}$:
$$f(x W_1 T \bar{T} W_2) = f(x W_1 W_2)$$

**Theorem 3 (Quantization Error Bound):**
Under bounded quantization noise ε:
$$\|f_{\text{quant}}(x) - f_{\text{fp}}(x)\|_2 \leq C \cdot \max_i \|T_i\|_{\text{op}} \cdot \varepsilon$$
where C depends on network depth and activation bounds

</div>

---

## 📈 Experimental Results: Static Quantization

<div class="compact">

**Model Performance (WikiText-2 Perplexity):**
- **INT4 Static Quantization:**
  - Up to 3.9× speedup over FP16
  - Minimal accuracy degradation
  - No custom kernel requirements

**Comparison with Prior Work:**
- **Accuracy:** On par or exceeding most methods
- **Speed:** Only slightly lower accuracy than 29% slower methods
- **Memory:** Significant reduction in model footprint
- **Overhead:** Minimal additional compute cost

</div>

---

## 🔬 Ablation Studies & Analysis
**Component Impact:**

<div class="two-columns">

1. **Pre-RoPE Transform:**
   - Critical for query-key quantization
   - Enables aggressive compression
   - Maintains attention mechanism

2. **Value Transform:**
   - Significant improvement in value pathway
   - No impact on attention computation
   - Reduces quantization artifacts

<div>

3. **Residual Scaling:**
   - Major impact on stability
   - Improves overall quantization
   - Nearly free computation

4. **Up Projection Scaling:**
   - Better MLP block quantization
   - Preserves activation patterns
   - Zero runtime cost


<div>


---

## 🌟 Key Achievements & Impact

<div class="highlight">

**Breakthrough Results:**
- **Static INT4:** Enables efficient quantization without dynamic overhead
- **Speed:** Up to 3.9× speedup over FP16
- **Quality:** Minimal accuracy degradation
- **Practicality:** No custom kernels required

</div>

**Technical Innovations:**

<div class="two-columns compact">


  - First comprehensive FPT framework for LLMs
  - Novel transforms exploiting transformer architecture
  - Efficient optimization strategy
  - Hardware-friendly implementation
  
<div>

**Practical Impact:**
  - Makes LLM deployment more efficient
  - Reduces computational costs
  - Enables edge device deployment
  - Maintains model quality

</div>

---

## 🔍 Comparison with Related Work

<div class="compact">

**vs Traditional Methods:**
- **SmoothQuant:** More expressive transforms, better performance
- **QuaRot:** No custom kernel requirement, better efficiency
- **SpinQuant:** More comprehensive transform set
- **FlatQuant:** Better speed-accuracy trade-off

**Key Advantages:**
- **Mergeable Operations:** Most transforms have zero runtime cost
- **Hardware Friendly:** Works with standard integer arithmetic
- **Flexibility:** Adaptable to different architectures
- **Scalability:** Proven on various model sizes

</div>

---

## 📞 Conclusion & Future Directions


**Key Takeaways:**
- **Novel Framework:** Comprehensive FPT approach for LLM quantization
- **Practical Solution:** No custom kernels, minimal overhead
- **Strong Results:** 3.9× speedup with maintained accuracy
- **Future Impact:** Enables efficient LLM deployment across devices

**Future Directions:**
- Extending to other architectures
- Exploring new transform types
- Further hardware optimizations
- Integration with other compression methods 