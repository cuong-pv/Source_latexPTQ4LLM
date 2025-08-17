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

# FlatQuant: Flatness Matters for LLM Quantization

### Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, Jun Yao

---

# Motivation: Flatness for Quantization

- Large Language Models (LLMs) are memory- and compute-intensive.
- Quantization reduces precision to accelerate inference and save memory.
- **Key challenge:** Outliers in weights/activations cause large quantization errors.
- **Flatness** (uniform channel distributions) is crucial for minimizing quantization error.

<div class="highlight">
Existing pre-quantization transforms (per-channel scaling, Hadamard) are sub-optimal for flatness and may add inference overhead.
</div>

---

# Problem & Limitations of Prior Art


- **Per-channel scaling:** Only balances outliers within channels, not across them.
- **Hadamard transform:** Rotates channels but ignores layer-specific characteristics; not always optimal.
- Both add runtime overhead, limiting speedup.

<div class="two-columns">
<div>

- Per-channel scaling: $\mathbf{Y} = (\mathbf{X} \mathrm{diag}(\mathbf{c})^{-1}) (\mathrm{diag}(\mathbf{c}) \mathbf{W}^\top)$

- Hadamard: $\mathbf{Y} = (\mathbf{X} \mathbf{H}) (\mathbf{H}^\top \mathbf{W}^\top)$


</div>
<div>

<iframe src="figures/channel_magnitude/channel_magnitude.pdf" width="100%" height="500" frameborder="0" />


<!-- <img src="figures/channel_magnitude/channel_magnitude.pdf" alt="Channel Magnitude" style="width:100%" /> -->
</div>
</div>

---

# FlatQuant: Method Overview

**Goal:** Learn fast, layer-wise affine transformations to flatten weights/activations for quantization.

## Core Components
1. **Learnable Affine Transform**: $\mathbf{P}$ per layer to reshape activation/weight distributions
2. **Kronecker Decomposition**: $\mathbf{P} = \mathbf{P}_1 \otimes \mathbf{P}_2$ for efficiency
3. **Per-Channel Scaling**: Learnable diagonal matrix $\text{diag}(\mathbf{c})$
4. **Adaptive Clipping**: Layer-specific thresholds $\alpha_w, \alpha_a$
5. **Fused Implementation**: Single kernel for minimal overhead

---

# Method: Affine Transformation for Flatness

## Mathematical Foundation

**Linear Layer Computation:**<div class="formula">
$$\mathbf{Y} = \mathbf{X} \mathbf{W}^\top$$
</div>

**FlatQuant Transformation:**<div class="formula">
$$\mathbf{Y} = (\mathbf{X} \text{diag}(\mathbf{c}) \mathbf{P}) (\mathbf{P}^{-1} \text{diag}(\mathbf{c})^{-1} \mathbf{W}^\top)$$
</div>

**Optimization Objective:**<div class="formula">
$$\mathbf{P}^*, \mathbf{c}^* = \arg\min_{\mathbf{P}, \mathbf{c}} \| \mathbf{Y} - \mathcal{Q}(\mathbf{X} \text{diag}(\mathbf{c}) \mathbf{P}) \mathcal{Q}(\mathbf{P}^{-1} \text{diag}(\mathbf{c})^{-1} \mathbf{W}^\top) \|_F^2$$
</div>

Where $\mathcal{Q}(\cdot)$ is the quantization function and $\mathbf{P}$ must be invertible.

**Challenge**: Direct optimization of $\mathbf{P} \in \mathbb{R}^{d \times d}$ requires $O(d^2)$ parameters.

---

# Kronecker Product Decomposition: Mathematical Details


**Kronecker Product Definition:**<div class="formula">
$$\mathbf{P} = \mathbf{P}_1 \otimes \mathbf{P}_2 = \begin{bmatrix}
\mathbf{P}_1^{(1,1)} \mathbf{P}_2 & \mathbf{P}_1^{(1,2)} \mathbf{P}_2 & \cdots \\
\mathbf{P}_1^{(2,1)} \mathbf{P}_2 & \mathbf{P}_1^{(2,2)} \mathbf{P}_2 & \cdots \\
\vdots & \vdots & \ddots
\end{bmatrix}$$
</div>

**Dimension Requirements:**<div class="formula">
$$\mathbf{P}_1 \in \mathbb{R}^{n_1 \times n_1}, \quad \mathbf{P}_2 \in \mathbb{R}^{n_2 \times n_2}, \quad n = n_1 \cdot n_2$$
</div>

**Parameter Reduction:**<div class="formula">
$$\text{Parameters: } n_1^2 + n_2^2 \ll n^2 = (n_1 \cdot n_2)^2$$
</div>

**Optimal Configuration**: When $n_1 = n_2 = \sqrt{n}$, parameters reduce from $n^2$ to $2\sqrt{n}^2 = 2n$.

---

# Kronecker Product Properties for FlatQuant

## Mathematical Properties Used in FlatQuant

**Property 1: Vec-Kronecker Identity**<div class="formula">
$$(\mathbf{P}_1 \otimes \mathbf{P}_2) \text{vec}(\mathbf{X}) = \text{vec}(\mathbf{P}_2 \mathbf{X} \mathbf{P}_1^\top)$$
</div>

**Property 2: Inverse of Kronecker Product**<div class="formula">
$$(\mathbf{P}_1 \otimes \mathbf{P}_2)^{-1} = \mathbf{P}_1^{-1} \otimes \mathbf{P}_2^{-1}$$
</div>

**Property 3: Transpose of Kronecker Product**<div class="formula">
$$(\mathbf{P}_1 \otimes \mathbf{P}_2)^\top = \mathbf{P}_1^\top \otimes \mathbf{P}_2^\top$$
</div>

**Property 4: Mixed-Product Rule**<div class="formula">
$$(\mathbf{A} \otimes \mathbf{B})(\mathbf{C} \otimes \mathbf{D}) = (\mathbf{A}\mathbf{C}) \otimes (\mathbf{B}\mathbf{D})$$
</div>

---

## Efficient Implementation via Reshape

**Vectorization and Reshape:** For input $\mathbf{x} \in \mathbb{R}^{n_1 n_2}$:<div class="formula">
$$\mathbf{x} \rightarrow \mathbf{X} \in \mathbb{R}^{n_2 \times n_1}, \quad (\mathbf{P}_1 \otimes \mathbf{P}_2) \mathbf{x} = \text{vec}(\mathbf{P}_2 \mathbf{X} \mathbf{P}_1^\top)$$
</div>

<div class="two-columns">
<div>

**Forward Transformation Algorithm:**
1. **Reshape**: $\mathbf{x} \rightarrow \mathbf{X} \in \mathbb{R}^{n_2 \times n_1}$
2. **Right multiply**: $\mathbf{X}' = \mathbf{X} \mathbf{P}_1^\top$
3. **Left multiply**: $\mathbf{X}'' = \mathbf{P}_2 \mathbf{X}'$
4. **Vectorize**: $\mathbf{y} = \text{vec}(\mathbf{X}'')$

</div>
<div>

**Inverse Transformation Algorithm:**
1. **Reshape**: $\mathbf{y} \rightarrow \mathbf{Y} \in \mathbb{R}^{n_2 \times n_1}$
2. **Left multiply**: $\mathbf{Y}' = \mathbf{P}_2^{-1} \mathbf{Y}$
3. **Right multiply**: $\mathbf{Y}'' = \mathbf{Y}' (\mathbf{P}_1^{-1})^\top$
4. **Vectorize**: $\mathbf{x} = \text{vec}(\mathbf{Y}'')$

</div>
<div>

---

## Computational Complexity Analysis

**Direct Matrix Multiplication:**<div class="formula">
$$\text{Cost} = O(n^2) = O((n_1 n_2)^2) = O(n_1^2 n_2^2)$$
</div>

**Kronecker-based Multiplication:**<div class="formula">
$$\text{Cost} = O(n_1^2 n_2 + n_2^2 n_1) = O(n_1 n_2 (n_1 + n_2))$$
</div>

**Speedup Factor:** When $n_1 = n_2 = \sqrt{n}$:<div class="formula">
$$\text{Speedup} = \frac{n^2}{2n\sqrt{n}} = \frac{\sqrt{n}}{2}$$
</div>

---

## Memory Efficiency

**Parameter Storage:**
- **Full matrix**: $n^2$ parameters
- **Kronecker form**: $n_1^2 + n_2^2$ parameters
- **Memory reduction**: $\frac{n_1^2 + n_2^2}{n^2} = \frac{n_1^2 + n_2^2}{(n_1 n_2)^2}$

**Optimal Factorization:** When $n_1 = n_2 = \sqrt{n}$:<div class="formula">
$$\text{Memory ratio} = \frac{2n}{n^2} = \frac{2}{\sqrt{n}}$$
</div>

---

# Kronecker Properties in FlatQuant Implementation

## Why Kronecker Decomposition Works for FlatQuant

**Dimension Compatibility:** For typical transformer dimensions:
- Hidden size: $d = 4096 = 64 \times 64$
- FFN size: $d_{ff} = 11008 \approx 105 \times 105$
- Attention heads: $d_h = 128 = 8 \times 16$

**Practical Benefits:**

<div class="two-columns">
<div>

**Memory Savings:**
- LLaMA-7B: $4096^2 \rightarrow 2 \times 64^2 = 8192$ parameters
- **Reduction factor**: $512\times$ smaller
- **Total memory**: $\sim$99.8% reduction per layer

</div>
<div>

**Compute Savings:**
- Matrix multiplication: $O(n^2) \rightarrow O(n^{1.5})$
- **For $n=4096$**: $16M \rightarrow 524K$ operations
- **Speedup**: $\sim$30× faster per transformation

</div>
</div>

---

## Implementation Strategy in Practice

**Reshape-based Algorithm:**<div class="formula">
$$\mathbf{P} \mathbf{x} = \text{vec}(\mathbf{P}_2 \cdot \text{reshape}(\mathbf{x}, n_2, n_1) \cdot \mathbf{P}_1^\top)$$
</div>

**Key Implementation Details:**
- **Memory layout**: Column-major for efficient BLAS operations
- **Batch processing**: Vectorized operations across sequence length
- **Gradient computation**: Automatic differentiation through reshape operations
- **Numerical stability**: Proper conditioning of $\mathbf{P}_1, \mathbf{P}_2$ matrices

---

## Kronecker Structure in Transformer Layers

**Self-Attention Projections:**<div class="formula">
$$\mathbf{W}_q = (\mathbf{P}_{q,1} \otimes \mathbf{P}_{q,2})^{-1} \text{diag}(\mathbf{c}_q)^{-1} \mathbf{W}_{q,\text{orig}}$$
</div>

**Feed-Forward Networks:**<div class="formula">
$$\mathbf{W}_{\text{up}} = (\mathbf{P}_{\text{up},1} \otimes \mathbf{P}_{\text{up},2})^{-1} \text{diag}(\mathbf{c}_{\text{up}})^{-1} \mathbf{W}_{\text{up},\text{orig}}$$
</div>

**Inverse Efficiency:** Using Property 2:<div class="formula">
$$(\mathbf{P}_1 \otimes \mathbf{P}_2)^{-1} = \mathbf{P}_1^{-1} \otimes \mathbf{P}_2^{-1}$$
</div>

Only need to invert smaller matrices $\mathbf{P}_1, \mathbf{P}_2$ independently.

---

# Per-Channel Scaling and Adaptive Clipping

## Learnable Scaling Parameters

**Per-Channel Scaling Matrix:**<div class="formula">
$$\text{diag}(\mathbf{c}) = \begin{bmatrix}
c_1 & 0 & \cdots & 0 \\
0 & c_2 & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
0 & 0 & \cdots & c_d
\end{bmatrix}$$
</div>

**Constraint**: $c_i > 0$ for all $i$ to ensure invertibility.

---

## Adaptive Clipping with Sigmoid Parameterization

**Activation Clipping:**<div class="formula">
$$\text{clip}(\mathbf{x}, \alpha_a) = \text{clamp}(\mathbf{x}, -\alpha_a, \alpha_a)$$
</div>

**Weight Clipping:**<div class="formula">
$$\text{clip}(\mathbf{W}, \alpha_w) = \text{clamp}(\mathbf{W}, -\alpha_w, \alpha_w)$$
</div>

**Learnable Thresholds:**<div class="formula">
$$\alpha_a = \sigma(\tilde{\alpha}_a) \cdot \alpha_{\max}^{(a)}, \quad \alpha_w = \sigma(\tilde{\alpha}_w) \cdot \alpha_{\max}^{(w)}$$
</div>

Where $\sigma(\cdot)$ is the sigmoid function and $\tilde{\alpha}_a, \tilde{\alpha}_w$ are unconstrained learnable parameters.

---

# Complete Training Objective

## Block-wise Optimization

**Per-Layer Loss Function:**<div class="formula">
$$\mathcal{L}_l(\Theta_l) = \| \mathcal{F}_l(\mathbf{X}) - \hat{\mathcal{F}}_l(\mathbf{X}; \Theta_l) \|_F^2$$
</div>

**Parameter Set:**<div class="formula">
$$\Theta_l = \{\mathbf{P}_{1,l}, \mathbf{P}_{2,l}, \mathbf{c}_l, \tilde{\alpha}_{a,l}, \tilde{\alpha}_{w,l}\}$$
</div>

**Quantized Forward Pass:**<div class="formula">
$$\hat{\mathcal{F}}_l(\mathbf{X}) = \mathcal{Q}(\text{clip}(\mathbf{X} \text{diag}(\mathbf{c}_l) \mathbf{P}_l, \alpha_{a,l})) \mathcal{Q}(\text{clip}(\mathbf{P}_l^{-1} \text{diag}(\mathbf{c}_l)^{-1} \mathbf{W}_l^\top, \alpha_{w,l}))$$
</div>

---

## Gradient-Based Optimization

**Update Rule:** Using Adam optimizer with learning rate scheduling:<div class="formula">
$$\Theta_l^{(t+1)} = \Theta_l^{(t)} - \eta_t \cdot \text{Adam}(\nabla_{\Theta_l} \mathcal{L}_l(\Theta_l^{(t)}))$$
</div>

**Straight-Through Estimator** for quantization gradients:<div class="formula">
$$\frac{\partial \mathcal{Q}(x)}{\partial x} \approx \mathbf{1}_{|x| \leq \tau}$$
</div>

---

# Integration with Transformer Architecture

## Self-Attention Block Transformations

**Query, Key, Value Projections:**<div class="formula">
$$\mathbf{Q} = \mathcal{Q}(\mathbf{X} \text{diag}(\mathbf{c}_q) \mathbf{P}_q) \mathcal{Q}(\mathbf{P}_q^{-1} \text{diag}(\mathbf{c}_q)^{-1} \mathbf{W}_q^\top)$$
$$\mathbf{K} = \mathcal{Q}(\mathbf{X} \text{diag}(\mathbf{c}_k) \mathbf{P}_k) \mathcal{Q}(\mathbf{P}_k^{-1} \text{diag}(\mathbf{c}_k)^{-1} \mathbf{W}_k^\top)$$
$$\mathbf{V} = \mathcal{Q}(\mathbf{X} \text{diag}(\mathbf{c}_v) \mathbf{P}_v) \mathcal{Q}(\mathbf{P}_v^{-1} \text{diag}(\mathbf{c}_v)^{-1} \mathbf{W}_v^\top)$$
</div>

**Attention Computation:**<div class="formula">
$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d_k}}\right) \mathbf{V}$$
</div>

**Output Projection:**<div class="formula">
$$\mathbf{O} = \mathcal{Q}(\text{Attention} \cdot \text{diag}(\mathbf{c}_o) \mathbf{P}_o) \mathcal{Q}(\mathbf{P}_o^{-1} \text{diag}(\mathbf{c}_o)^{-1} \mathbf{W}_o^\top)$$
</div>

---

# Feed-Forward Network Transformations

## Two-Layer FFN with Gated Activations

**Up Projection (Gate & Up):**<div class="formula">
$$\mathbf{G} = \mathcal{Q}(\mathbf{X} \text{diag}(\mathbf{c}_g) \mathbf{P}_g) \mathcal{Q}(\mathbf{P}_g^{-1} \text{diag}(\mathbf{c}_g)^{-1} \mathbf{W}_g^\top)$$
$$\mathbf{U} = \mathcal{Q}(\mathbf{X} \text{diag}(\mathbf{c}_u) \mathbf{P}_u) \mathcal{Q}(\mathbf{P}_u^{-1} \text{diag}(\mathbf{c}_u)^{-1} \mathbf{W}_u^\top)$$
</div>

**Gated Activation:**<div class="formula">
$$\mathbf{H} = \text{SiLU}(\mathbf{G}) \odot \mathbf{U}$$
</div>

**Down Projection:**<div class="formula">
$$\mathbf{Y} = \mathcal{Q}(\mathbf{H} \text{diag}(\mathbf{c}_d) \mathbf{P}_d) \mathcal{Q}(\mathbf{P}_d^{-1} \text{diag}(\mathbf{c}_d)^{-1} \mathbf{W}_d^\top)$$
</div>

Where each transformation has its own Kronecker decomposition: $\mathbf{P}_* = \mathbf{P}_{*,1} \otimes \mathbf{P}_{*,2}$.

---

# Efficient Implementation Details

<div class="two-columns">
<div>

## Fused Kernel Operations

**Combined Operation Sequence:**
1. **Scale**: $\mathbf{X}' = \mathbf{X} \text{diag}(\mathbf{c})$
2. **Transform**: $\mathbf{X}'' = \mathbf{X}' \mathbf{P}$ (using Kronecker structure)
3. **Clip**: $\mathbf{X}''' = \text{clip}(\mathbf{X}'', \alpha_a)$
4. **Quantize**: $\mathbf{X}_q = \mathcal{Q}(\mathbf{X}''')$

**Memory Layout Optimization:**
- Reshape operations exploit memory coalescing
- Intermediate results kept in shared memory
- Minimized global memory accesses

</div>
<div>


## Theoretical Complexity Analysis

**Memory Complexity:**
- Original: $O(d^2)$ parameters per transformation
- FlatQuant: $O(\sqrt{d})$ parameters per transformation
- Total reduction: $O(d^{1.5})$ across all layers

**Computational Complexity:**
- Forward pass: $O(d \sqrt{d})$ per transformation
- Backward pass: $O(d \sqrt{d})$ for gradient computation
- Calibration: $O(T \cdot d \sqrt{d})$ for $T$ calibration steps


</div>
</div>

---

# Flatness Metrics and Analysis

## Quantitative Flatness Measures

**Channel Variance Metric:**<div class="formula">
$$\text{Flatness}_{\text{var}}(\mathbf{X}) = \frac{1}{\text{Var}(\{\|\mathbf{x}_i\|_2\}_{i=1}^d)}$$
</div>

**Maximum-to-Mean Ratio:**<div class="formula">
$$\text{Flatness}_{\text{ratio}}(\mathbf{X}) = \frac{1}{\frac{\max_i \|\mathbf{x}_i\|_2}{\text{mean}_i \|\mathbf{x}_i\|_2}}$$
</div>

**Entropy-Based Flatness:**<div class="formula">
$$\text{Flatness}_{\text{entropy}}(\mathbf{X}) = -\sum_{i=1}^d p_i \log p_i, \quad p_i = \frac{\|\mathbf{x}_i\|_2}{\sum_j \|\mathbf{x}_j\|_2}$$
</div>

--- 

## Theoretical Justification

**Quantization Error Bound:**<div class="formula">
$$\mathbb{E}[\|\mathbf{X} - \mathcal{Q}(\mathbf{X})\|_F^2] \leq \frac{1}{12} \sum_{i=1}^d (\Delta_i)^2$$
</div>

Where $\Delta_i$ is the quantization step size for channel $i$. Flatter distributions lead to more uniform $\Delta_i$ values and lower overall error.

---

# Experimental Results: Accuracy

- Evaluated on LLaMA-2/3, Qwen, DeepSeek
- Outperforms SOTA (QuaRot, SpinQuant, SmoothQuant, etc.) on PPL and QA tasks
- W4A4 quantization: <1% accuracy drop on LLaMA-3-70B (7.5% better than SpinQuant)
- Comparable results with RTN and GPTQ, but RTN is much faster

---

# Experimental Results: Efficiency

- Up to 2.3x prefill speedup, 1.7x decoding speedup (RTX3090)
- Minimal overhead from transformations (0.07x slowdown vs. 0.26x for QuaRot)
- Kronecker product enables best tradeoff between speed and accuracy

---

# Ablation & Flatness Analysis

- Ablation: Each component (learnable transform, scaling, clipping) improves accuracy
- FlatQuant leads to flatter channel distributions and lower quantization error
- Visualizations: Channel magnitude, error landscape, training loss vs. flatness

---

# Key Contributions

- Highlights the importance of flatness for LLM quantization
- Proposes fast, learnable affine transforms (Kronecker product)
- Fuses all operations for practical speedup
- Sets new SOTA for W4A4 quantization (accuracy + speed)
- Code: https://github.com/ruikangliu/FlatQuant

---

# Visualizations

<div class="two-columns">
<div>
<img src="figures/flatness_mse/flatness.pdf" alt="Flatness Evolution" style="width:100%" />
</div>
<div>
<img src="figures/mse_surface/llama-3-8b/mse_surface.pdf" alt="MSE Surface" style="width:100%" />
</div>
</div>

---

# Discussion & Future Work

- Flatness is a general principle for robust quantization
- FlatQuant can be extended to other architectures and quantization schemes
- Future: Explore mixed-precision, hardware-specific kernels, and theoretical analysis of flatness

