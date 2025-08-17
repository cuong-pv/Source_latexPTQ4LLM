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

# Qronos: Post-Training Quantization
## Correcting the Past by Shaping the Future

### Shihao Zhang, Haoyu Zhang, Ian Colbert, Rayan Saab

---

# Motivation: The Quantization Challenge

## **Current State of PTQ Methods**
- **OPTQ**: Sequential rounding + future weight adjustment
  - ❌ **No correction** for activation quantization errors
  - ❌ **No correction** for errors from previously quantized layers

- **GPFQ**: Explicit error correction for weights + activations
  - ❌ **No diffusion** of errors to future unquantized weights
  - ❌ Limited to "greedy path following"

## **The Gap**

<div class="highlight">

**No existing method combines both error correction AND error diffusion while handling mismatched input pairs (X, X̃)**

</div>

---

# The Quantization Pipeline

```
┌─────────────────┐    ┌─────────────────┐
│     Stage 1     │    │     Stage 2     │
│ Transformations │ ── │ Rounding        │
│ • SmoothQuant   │    │ Functions       │
│ • Hadamard      │    │ • RTN           │
│ • MagR          │    │ • OPTQ          │
│ • QuaRot        │    │ • GPFQ          │
└─────────────────┘    │ • Qronos        │
                       └─────────────────┘
```

**Qronos focuses on Stage 2 while being compatible with all Stage 1 transformations**

---

# Problem Formulation

## **Layer-wise Reconstruction Error**
Traditional approach aims to minimize:

<div class="formula">

$$\min_{Q \in \mathcal{A}^{N \times N'}} \|XW - XQ\|_F^2$$

</div>

## **Mismatched Input Problem**
In practice, earlier layer quantization creates mismatched inputs:

<div class="formula">

$$\min_{Q \in \mathcal{A}^{N \times N'}} \|XW - \widetilde{X}Q\|_F^2$$

</div>

Where:
- **X**: Original calibration data from unquantized model
- **$\widetilde{X}$**: Calibration data from partially quantized model
- **W**: Original weights, **Q**: Quantized weights

---

# Qronos Algorithm: Core Idea

## **Two-Phase Iterative Process**

<div class="compact">

**At each iteration, Qronos alternates between:**

1. **Error Correction**: Find optimal quantized weight for current position
2. **Error Diffusion**: Update remaining weights to compensate for error

</div>

### **Phase 1: Error Correction**

<div class="formula">

$$q_t = \underset{p \in \mathcal{A}}{\arg\min} \frac{1}{2} \| Xw - \sum_{j=1}^{t-1} q_j \widetilde{X}_j - p \widetilde{X}_t - \sum_{j=t+1}^{N} w^{(t-1)}_j \widetilde{X}_j \|^2$$

</div>

---

# Qronos Algorithm: Error Diffusion

### **Phase 2: Error Diffusion**

<div class="formula">

$$w^{(t)}_{\geq t+1} = \underset{(v_{t+1}, \dots, v_N)}{\arg\min} \frac{1}{2} \| Xw - \sum_{j=1}^{t} q_j \widetilde{X}_j - \sum_{j=t+1}^{N} v_j \widetilde{X}_j \|^2$$

</div>

**Key Insight**: After quantizing weight at position t, update all future weights to minimize the reconstruction error for the entire target output Xw.

---

# Qronos Algorithm: Closed-Form Solutions

## **Explicit Solutions**

### **Error Correction:**

<div class="formula">

$$q_t = \mathcal{Q}\left(\frac{\left\langle Xw - \sum_{j=1}^{t-1} q_j \widetilde{X}_j - \sum_{j=t+1}^{N} w^{(t-1)}_j \widetilde{X}_j, \widetilde{X}_t \right\rangle}{\|\widetilde{X}_t\|^2}\right)$$

</div>

### **Error Diffusion:**

<div class="formula">

$$w^{(t)}_{\geq t+1} = \widetilde{X}_{\geq t+1}^{\dagger} \left( Xw - \widetilde{X}_{\leq t} q_{\leq t} \right)$$

</div>

**Problem**: Direct computation is computationally expensive!

---

# Efficient Implementation

## **Key Theoretical Results**

### **Theorem 1: RTN Equivalence (t ≥ 2)**
For iterations t ≥ 2, complex optimization reduces to simple round-to-nearest:

<div class="formula">

$$q_t = \mathcal{Q}(w^{(t-1)}_t)$$

</div>

---

# Efficient Implementation: Cholesky Update

### **Theorem 2: Cholesky Optimization**
Weight updates computed efficiently using Cholesky decomposition:

<div class="formula">

$$w^{(t)}_{\geq t+1} = w^{(t-1)}_{\geq t+1} - (w^{(t-1)}_t - q_t) \frac{L_{\geq t+1,t}}{L_{tt}}$$

</div>

Where $H^{-1} = (\widetilde{X}^T \widetilde{X})^{-1} = LL^T$

**Benefit**: Transforms O(mN²) complexity to O(N²)

---

# Efficient Implementation: Algorithm

<div class="compact">

```python
# Qronos Efficient Implementation
def qronos_quantization(X, X_tilde, W):
    H_inv = cholesky_decomposition((X_tilde.T @ X_tilde).inv())
    
    for w in W.columns:  # Parallel processing
        q = zeros(N)
        w_current = copy(w)
        
        # First iteration (special case)
        q[1] = quantize(compute_first_q(X, X_tilde, w))
        w_current[2:] = compute_first_w(X, X_tilde, w, q[1])
        
        # Remaining iterations (efficient)
        for t in range(2, N+1):
            q[t] = quantize(w_current[t])           # RTN
            w_current[t+1:] -= L[t+1:,t] * (w_current[t] - q[t]) / L[t,t]
    
    return Q
```

</div>

---

# Runtime Analysis

## **Computational Complexity**

### **Direct Implementation**
- **Memory**: O(mN) where m >> N
- **Time**: O(mN²) per iteration

### **Efficient Implementation**
- **Memory**: O(N²) - **18× reduction** for Llama3.1-8B
- **Time**: O(N²) - **13.8× speedup** in microbenchmarks

## **Memory Optimization**
Replace large matrices with square matrices:

<div class="formula">

$$G = \widetilde{X}^T X \in \mathbb{R}^{N×N}, \quad H = \widetilde{X}^T \widetilde{X} \in \mathbb{R}^{N×N}$$

</div>

---

# Theoretical Connections

## **Relationship to Existing Methods**

### **GPFQ Connection**
- Qronos handles mismatched inputs (X ≠ X̃) that GPFQ struggles with
- Adds essential error diffusion that GPFQ lacks

### **OPTQ Connection**
- Similar Cholesky-based implementation
- **Novel insight**: OPTQ greedily corrects cumulative quantization error

### **Unified Framework**

<div class="highlight">

**Qronos subsumes and surpasses both OPTQ and GPFQ by combining their strengths while addressing their limitations**

</div>

---

# Experimental Results: Ultra-Low Bit

## **2-bit and 1.58-bit Weight Quantization**

| Model | Bits | Method | WikiText2 PPL | 0-shot Acc |
|-------|------|--------|---------------|-------------|
| Llama3-8B | 2-bit | OPTQ | 19.0 | 40.7% |
| | | GPFQ | 18.0 | 39.8% |
| | | **Qronos** | **12.4** | **45.3%** |
| Llama3-8B | 1.58-bit | OPTQ | 3e2 | 32.4% |
| | | GPFQ | 6e2 | 32.3% |
| | | **Qronos** | **34.8** | **33.5%** |

**Qronos provides massive improvements at extreme quantization levels**

---

# Experimental Results: Standard Quantization

## **4-bit and 3-bit Weight-Only Quantization**

<div class="two-columns">

### **4-bit Results (Llama3-8B)**
| Transform | Method | PPL | Acc |
|-----------|--------|-----|-----|
| None | OPTQ | 6.5 | 70.2% |
| | **Qronos** | **6.4** | **71.3%** |
| HIP | OPTQ | 6.3 | 72.1% |
| | **Qronos** | **6.2** | **72.2%** |

### **3-bit Results (Llama3-8B)**
| Transform | Method | PPL | Acc |
|-----------|--------|-----|-----|
| None | OPTQ | 11.4 | 53.8% |
| | **Qronos** | **9.3** | **58.1%** |
| HIP | OPTQ | 8.8 | 59.2% |
| | **Qronos** | **7.9** | **63.7%** |

</div>

---

# Compatibility with Transformations

## **Stage 1 + Stage 2 Combinations**

<div class="compact">

### **Tested Transformations:**
- **SmoothQuant**: Weight-activation scaling equalization
- **MagR**: Weight magnitude reduction via ℓ∞ optimization  
- **HIP**: Hadamard-based incoherence processing
- **QuaRot**: Rotation-based outlier elimination

### **Key Insight:**

<div class="highlight">

**Qronos consistently outperforms existing rounding methods across ALL quantization transformations**

</div>

**This demonstrates the orthogonal nature of rounding improvements to transformation techniques**

</div>

---

# Weight-Activation Quantization

## **Beyond Weight-Only Quantization**

### **Challenge**: Quantizing both weights AND activations
- Activations have different statistical properties
- Dynamic range varies across layers
- Outlier handling becomes critical

### **Qronos Advantages**:
- Explicit correction for **activation quantization errors**
- Handles **mismatched input pairs** naturally
- Compatible with **QuaRot** and **SpinQuant** transformations

**First method to systematically address both weight and activation quantization errors simultaneously**

---

# Key Innovations: Mathematical

## **Mathematical Contributions**

<div class="compact">

1. **Disciplined Optimization Framework**
   - Principled alternation between correction and diffusion
   - Handles mismatched input pairs explicitly

2. **Efficient Implementation**
   - RTN equivalence for t ≥ 2
   - Cholesky-based weight updates
   - 13.8× runtime improvement

3. **Theoretical Insights**
   - Novel interpretation of OPTQ
   - Unified view of existing methods

</div>

---

# Key Innovations: Practical Impact

## **Practical Contributions**

<div class="compact">

1. **State-of-the-art Results**
   - Massive improvements at 2-bit and below
   - Consistent gains at 3-4 bits
   - First successful ultra-low bit quantization

2. **Universal Compatibility**
   - Works with any Stage 1 transformation
   - Supports weight-only and weight-activation
   - Hardware-friendly implementation

3. **Scalability**
   - 18× memory reduction
   - Parallel processing capability
   - Production-ready algorithm

</div>

---

# Future Directions

## **Potential Extensions**

### **Algorithmic Improvements**
- Adaptive damping strategies
- Block-wise optimization refinements
- Mixed-precision quantization

### **Application Domains**
- Vision transformers
- Multimodal models
- Edge deployment scenarios

### **Theoretical Analysis**
- Convergence guarantees
- Approximation bounds
- Optimal quantization grids

---

# Conclusion

## **Qronos: A Paradigm Shift in PTQ**

<div class="highlight">

**Qronos is the first method to simultaneously:**
- ✅ Correct errors from weights, activations, AND previous layers
- ✅ Diffuse errors to future unquantized weights  
- ✅ Handle mismatched input pairs explicitly
- ✅ Provide efficient, scalable implementation
- ✅ Achieve state-of-the-art results across all settings

</div>

### **Impact**
- **Theoretical**: Unified framework for understanding PTQ methods
- **Practical**: Production-ready algorithm with massive improvements
- **Future**: Foundation for next-generation quantization research

---

# Questions & Discussion

## Thank you for your attention!

### **Key Takeaways**
1. **Problem**: Existing PTQ methods miss critical error sources
2. **Solution**: Qronos combines correction + diffusion optimally  
3. **Result**: State-of-the-art quantization with efficient implementation

### **Resources**
- Paper: "Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization"
- Code: Available through Brevitas quantization library
- Models: Llama3 family evaluations on WikiText2 + zero-shot tasks
