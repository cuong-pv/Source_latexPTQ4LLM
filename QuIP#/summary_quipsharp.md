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
    padding: 0.5em;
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

# 🚀 QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks

**Authors**: Cornell University Team  
**Venue**: ICML 2024  
**Problem**: Achieving extreme compression (≤4 bits) with fast inference  
**Solution**: RHT + E8 lattice codebooks + BlockLDLQ + Fine-tuning  

<div class="highlight">First PTQ method where 3-bit models scale better than 4-bit models</div>

---

# 🎯 Motivation: Breaking Quantization Barriers

## The Extreme Compression Challenge
- **LLaMA-2 70B**: 140GB in FP16 → <20GB at 2-bit
- **Existing methods fail** at extreme compression (≤4 bits)
- **Inference speed matters**: Memory-bound autoregressive decoding

## Key Insight: Design for Speed AND Quality
> *"PTQ methods need both good compression AND fast inference"*

**Problems with existing approaches:**
- AWQ/OmniQuant: Fail at 2-bit  
- AQLM: Good quality but **slower than FP16** (cache misses)
- QuIP: Good 2-bit but inefficient Kronecker factorization

<div class="highlight">QuIP# designed from ground up for fast, high-quality extreme quantization</div>

---

# 💡 Core Innovation: Three-Pronged Approach

## QuIP# Framework Components

<div class="three-columns">
<div>

### 1. Randomized Hadamard Transform
- **Better incoherence** than Kronecker
- **O(n log n)** vs O(n√n) complexity
- **No floating-point multiplies**

</div>
<div>

### 2. E8 Lattice Codebooks  
- **Optimal 8D ball packing**
- **Hardware-friendly structure**
- **1KiB cache footprint**

</div>
<div>

### 3. BlockLDLQ + Fine-tuning
- **Vector quantization** support
- **Block adaptive rounding**
- **Inter-layer fine-tuning**

</div>
</div>

## Revolutionary Result
**First 3-bit model to outperform 4-bit models in scaling**

---

# 🛠️ Method: Randomized Hadamard Transform (RHT)

<div class="two-columns">
<div>

## RHT Incoherence Processing
**Transform**: x → VSx where V is Hadamard matrix, S is random signs

Formulation<div class="formula">
$$\hat{W} \leftarrow \text{Had}(\text{diag}(S_U)\text{Had}(\text{diag}(S_V) W^T)^T)$$
$$\hat{H} \leftarrow \text{Had}(\text{diag}(S_V) \text{Had}(\text{diag}(S_V) H)^T)$$
</div>

</div>
<div>

**Superior Theoretical Properties**<div class="formula">
$$\mu_H = \sqrt{2 \log\left( \frac{2 n^2}{\delta} \right)}, \quad \mu_W = 2 \log\left( \frac{4 mn}{\delta} \right)$$
</div>

**vs QuIP Kronecker**: μ = A² log²(size) → **log dependency instead of log²**

## Computational Advantages
- **Fast Walsh-Hadamard Transform**: O(n log n) time
- **No floating-point multiplies**: {-1, +1} entries only
- **Handles non-power-of-2** dimensions via factorization

---

# ⚙️ Algorithm: E8 Lattice Codebooks

**E8 Lattice Definition**<div class="formula">
$$E_8 = \left(\mathbb{Z}^8 \cup \left(\mathbb{Z}^8+\frac{1}{2}\right) \right) \cap \left\{ x \mid \mathbf{1}^T x \text{ is even} \right\}$$
</div>

**Brilliant insight**: Exploit E8 symmetries for compression

<div class="two-columns">
<div>

### Storage Scheme (16-bit codeword)
- **8 bits**: Entry in source codebook S
- **7 bits**: Sign flips  
- **1 bit**: ±1/4 shift

### Compression Benefit
- **2¹⁶ entries** but only **2⁸ lookups**
- **1KiB codebook** fits in L1 cache
- **Hardware-friendly** decoding

</div>
<div>

### Why E8 Works
- **Optimal 8D packing**: Highest kissing number
- **Ball-shaped**: Matches Gaussian distribution
- **Highly symmetric**: Enables compression
- **Fast decode**: <5 instructions per weight

### Scaling to Higher Bits
- **Residual VQ**: 4-bit = 2×2-bit E8P
- **3-bit**: 2-bit E8P + 1-bit E8

</div>
</div>

---

# 🔧 Method: BlockLDLQ Adaptive Rounding

**Extension of QuIP's LDLQ to vector quantization**<div class="formula">
$$H = \mathbf{L}^T \mathbf{D} \mathbf{L}$$
</div>

Where **L** is unit block lower triangular, **D** is block diagonal

**Block Adaptive Rounding**<div class="formula">
$$\hat{W}_k = \mathbf{Q}(W_k + (W_{:(k-1)} - \hat{W}_{:(k-1)})\mathbf{A}_k)$$
</div>

**Theoretical Guarantee**<div class="formula">
$$\mathbb{E}[\text{tr}((\hat{W} - W)H(\hat{W} - W)^T)] \leq \frac{g m \mu^2 \sigma^2}{n} \text{tr}(H^{1/2})^2$$
</div>

**Key insight**: Same improvement factor as scalar LDLQ

---

# 📊 Results: State-of-the-Art Performance

## Perplexity Comparison (LLaMA-2, WikiText-2)

<div class="two-columns">
<div>

### 2-bit Results
| Model | OmniQuant | AWQ | QuIP# |
|-------|-----------|-----|-------|
| 7B | Fails | Fails | **5.09** |
| 13B | Fails | Fails | **4.63** |
| 70B | Fails | Fails | **3.84** |

### vs AQLM (Context 4096)
| Model | AQLM 2-bit | QuIP# 2-bit |
|-------|------------|-------------|
| 7B | 6.25 | **5.09** |
| 13B | 5.75 | **4.63** |
| 70B | 4.65 | **3.84** |

</div>
<div>

### Breakthrough: 3-bit > 4-bit
**QuIP# 3-bit outperforms 4-bit models**

| Model | 4-bit | 3-bit | Improvement |
|-------|-------|-------|-------------|
| 7B | 3.28 | **3.23** | ✓ |
| 13B | 3.13 | **3.08** | ✓ |
| 70B | 2.85 | **2.84** | ✓ |

### Zero-shot Tasks
- **Consistent improvements** across all tasks
- **Close to FP16** at higher bitrates
- **Strong 2-bit performance** (previously impossible)

</div>
</div>

---

# ⚡ Speed & Efficiency: Fast Inference Reality

## Inference Speed Comparison

<div class="two-columns">
<div>

### Memory Bandwidth Utilization
- **QuIP#**: >50% peak bandwidth
- **AQLM**: Slower than FP16 (cache misses)
- **2× faster than QuIP** at same bitrate

### Cache-Friendly Design
**E8P Codebook**: 1KiB (fits in L1)
**vs AQLM**: 1MiB per layer (L1 = 256KB)

</div>
<div>

### Speed-Quality Frontier
| Method | Speed | Quality |
|--------|-------|---------|
| SpQR | Baseline | Good |
| SqueezeLLM | Baseline | Good |
| **QuIP#** | **+40%** | **Better** |
| AQLM | **Slower** | Good |

### Design Philosophy
> *"Fast inference constraints drive quantization choices"*

</div>
</div>

<div class="highlight">QuIP# proves that extreme compression and fast inference are compatible</div>

---

# 🔍 Ablation Studies: Understanding Components

<div class="two-columns">
<div>

## Component Contributions (LLaMA-2 7B)
**2-bit WikiText-2 Perplexity:**
- **Full QuIP#**: 5.09
- **No Fine-tuning**: 5.31  
- **No E8 Codebook**: 5.89
- **QuIP (baseline)**: 6.34

**Each component adds value**

## RHT vs Kronecker
**Theoretical improvements confirmed:**
- Better incoherence bounds
- Faster computation  
- Empirical performance gains

</div>
<div>

## Lattice Comparison
**E8 vs other lattices (MSE quantizing Gaussian):**
- **E8-based**: Lowest MSE
- **D4-based**: Higher MSE  
- **Half-integer**: Much higher MSE

## Fine-tuning Impact
- **Inter-layer optimization**
- **Consistent improvements** across bitrates
- **Minimal computational overhead**

</div>
</div>

## Cross-Model Validation
- **LLaMA-1 and LLaMA-2**: Consistent results
- **7B to 70B**: Scaling benefits
- **Multiple tasks**: Robust performance

---

# 🎯 Technical Deep Dive: Why E8 Lattice Works

## Mathematical Foundation

<div class="two-columns">
<div>

### Optimal Packing Properties
- **8D kissing number**: 240 (optimal)
- **Ball-shaped distribution**: Matches RHT output
- **High symmetry**: Enables compression

### Compression Mechanics
**Key insight**: Use lattice symmetries
- Even-parity sign flips preserve structure
- 7 + 1 bits encode all 8 sign flips
- Source codebook captures essentials

</div>
<div>

### Hardware Efficiency
**Cache hierarchy optimization:**
- L1: 1KiB E8P codebook
- Fast decode: Bitwise + lookup
- No random memory access

**vs Traditional VQ:**
- Exponential codebook growth
- Cache misses kill performance
- No structural exploitation

</div>
</div>

## Theoretical Insight
> *"Geometric structure + hardware constraints = optimal quantization"*

---

# 🏆 Key Contributions & Impact

## Technical Breakthroughs

<div class="three-columns">
<div>

**Algorithmic Innovation**
- RHT incoherence processing
- E8 lattice codebook design  
- BlockLDLQ extension
- Cache-conscious architecture

</div>
<div>

**Theoretical Advances**
- Improved incoherence bounds
- Block LDLQ optimality
- Vector quantization theory
- Speed-quality tradeoffs

</div>
<div>

**Practical Impact**
- First viable 2-bit LLMs
- 3-bit > 4-bit scaling
- Fast inference reality
- Industry deployment ready

</div>
</div>

<div class="two-columns">
<div>

## Paradigm Shift
- **Quality**: 3-bit outperforms 4-bit (refutes "4-bit optimal" claim)
- **Speed**: >50% memory bandwidth with extreme compression
- **Scalability**: 2-bit scales like higher bitrates

</div>
<div>

## Industry Impact
- **8× memory reduction** (FP16 → 2-bit)  
- **Real speedups** in production
- **New deployment scenarios** enabled

</div>
</div>

---

# 🔮 Future Directions & Extensions

## Theoretical Extensions

<div class="two-columns">
<div>

**Advanced Lattices**
- Higher-dimensional optimal packings
- Task-specific lattice design
- Dynamic lattice selection
- Multi-resolution approaches

**Algorithmic Improvements**  
- Advanced multi-codebook VQ
- Adaptive block sizes
- Layer-wise optimization
- Training-aware quantization

</div>
<div>

**System Integration**
- Custom hardware accelerators
- Memory hierarchy optimization
- Distributed inference
- Edge deployment

**Broader Applications**
- Computer vision models
- Multimodal architectures
- Scientific computing
- Real-time systems

</div>
</div>

---

# 🔍 Research Questions
- **Can 2-bit outperform 3-bit** with better methods?
- **Optimal lattice dimensions** for different architectures?
- **Joint optimization** of all components?

<div class="center green">

**QuIP# opens the door to practical extreme quantization**</div>

---

# 📝 Summary: QuIP#'s Revolutionary Impact

<div class="two-columns">
<div>

## Problem Solved
- **Extreme compression infeasibility** with fast inference
- **Quality-speed tradeoff** limitation
- **Cache-unfriendly** quantization methods

## Solution Delivered
- **RHT incoherence processing** (O(n log n))
- **E8 lattice codebooks** (optimal + hardware-friendly)
- **BlockLDLQ + fine-tuning** (quality improvements)

</div>
<div>

## Revolutionary Results
- **3-bit > 4-bit scaling** (first time ever)
- **Viable 2-bit LLMs** with fast inference
- **>50% memory bandwidth** utilization

## Lasting Impact
- **Refutes "4-bit optimal"** conventional wisdom
- **Practical extreme compression** deployment
- **Template for hardware-conscious** quantization

</div>
</div>

<div class="center green">

**QuIP#: The first method to achieve extreme compression without sacrificing speed**</div> 