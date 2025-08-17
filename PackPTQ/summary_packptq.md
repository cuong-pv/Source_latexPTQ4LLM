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

# Pack-PTQ: Advancing Post-training Quantization
## Pack-wise Reconstruction for Neural Networks

### Changjun Li, Runqing Jiang, Zhuo Song, Pengpeng Yu, Ye Zhang, Yulan Guo
#### Sun Yat-sen University & Aviation University of Air Force

---

# The Problem: Cross-Block Dependencies

## **Current PTQ Limitations**

<div class="compact">

- **Block-wise reconstruction**: Treats each block independently
- **Ignores cross-block dependencies**: Limited accuracy in low-bit quantization
- **Suboptimal reconstruction granularity**: Balance between overfitting and underfitting

</div>

## **Motivation Results**

<div class="highlight">

**W3/A3 quantization on ImageNet:**
- No Packing (block-wise): ~10% accuracy
- Random Packing: ~60% accuracy
- **Pack-PTQ (ours)**: ~80% accuracy

</div>

**Key insight**: Reconstruction granularity significantly impacts quantization performance!

---

# Pack-PTQ Overview

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ Hessian-guided   │    │ Pack-based       │    │ Pack-wise        │
│ Adaptive Packing │ ── │ Mixed-precision  │ ── │ Reconstruction   │
│ • Block scoring  │    │ • Sensitivity    │    │ • Joint          │
│ • Pack formation │    │   analysis       │    │   optimization   │
└──────────────────┘    │ • Bit allocation │    └──────────────────┘
                        └──────────────────┘
```

**Three key components working together to preserve cross-block dependencies**

---

# Hessian-guided Adaptive Packing

## **Block Importance Metric**

Starting with Taylor expansion for block output perturbation:

<div class="formula">

$$\mathcal{L}_{q}^{b} = \mathbb{E}[\mathcal{L}(\mathbf{z} + \Delta \mathbf{z})] - \mathbb{E}[\mathcal{L}(\mathbf{z})] \approx \Delta \mathbf{z}^\top {\mathbf{g}}^{(\mathbf{z})} + \frac{1}{2} \Delta \mathbf{z}^\top {\mathbf{H}}^{(\mathbf{z})} \Delta \mathbf{z}$$

</div>

Where **z** is block output and **Δz** is the quantization-induced change.

---

# Efficient Hessian Approximation

## **Theoretical Foundation**

<div class="compact">

**Theorem**: For random vector Δz with i.i.d. components ~ N(0, σ²), the expectation of Hessian elements can be approximated as:

</div>

<div class="formula">

$$\mu_{{\mathbf{H}}^{(\mathbf{z})}} \approx \frac{\mathbb{E} [\Delta \mathbf{z}^\top {\mathbf{H}}^{(\mathbf{z})} \Delta \mathbf{z}]}{\mathbb{E} [\Delta \mathbf{z}^\top \Delta \mathbf{z}]}$$

</div>

## **Block Importance Score**

<div class="formula">

$$S = \frac{\mathbb{E} [2 \times (\mathcal{L}_{q}^{b} - \Delta \mathbf{z}^\top {\mathbf{g}}^{(\mathbf{z})})]}{\mathbb{E} [\Delta \mathbf{z}^\top \Delta \mathbf{z}]}$$

</div>

**Low S** → minimal impact on subsequent blocks → suitable pack boundary

---

# Adaptive Packing Strategy

## **Pack Formation Algorithm**

<div class="compact">

Given blocks B = {B₁, B₂, ..., Bₙ} with importance scores S = {S₁, S₂, ..., Sₙ}:

1. **Initialize search scope**: tₛ = 1, tₑ = n
2. **Find minimum score**: t_min = argmin(S[t]) for t ∈ [tₛ, tₑ]
3. **Form pack**: P = {B_t_min, ..., B_tₑ}
4. **Update scope**: tₑ = t_min - 1
5. **Repeat** until all blocks assigned

</div>

<div class="formula">

$$P = \left\{ \bigcup_{t=t_{\text{min}}}^{t_e} B_t \;\middle|\; t_{\text{min}} = \arg\min_{t_s \leq t \leq t_e} S[t] \right\}$$

</div>

**Result**: Non-overlapping packs with tightly coupled blocks within each pack

---

# Pack-based Mixed-precision Quantization

## **Optimization Objective**

Different packs exhibit varying quantization sensitivities:

<div class="formula">

$$\max_{\{b_1, b_2, ..., b_M\}} \sum_{j=1}^{M} b_j \cdot \Omega_j \quad \text{s.t.} \quad \sum_{j=1}^{M} b_j \cdot p_j \leq C$$

</div>

Where:
- **M**: number of packs
- **bⱼ**: bit-width for j-th pack
- **pⱼ**: parameters in j-th pack  
- **C**: memory constraint

---

# Pack Sensitivity Calculation

## **Pack Sensitivity Metric**

<div class="formula">

$$\Omega_j = \frac{1}{n_j} \sum_{i=1}^{n_j} (S_{j}[i] \cdot \mathcal{L}^q_{j}[i])$$

</div>

Where:
- **nⱼ**: number of blocks in j-th pack
- **Sⱼ[i]**: importance score of i-th block in pack j
- **Lᵠⱼ[i]**: quantization loss of i-th block in pack j

<div class="highlight">

**Strategy**: High-sensitivity packs → Higher bit-widths<br/>
Low-sensitivity packs → Aggressive quantization

</div>

---

# Pack-wise Reconstruction

## **Reconstruction Loss**

<div class="formula">

$$\mathcal{L}_{rec} = \mathbb{E}[||P^{(l)}_q(x^{(l)}) - P^{(l)}(x^{(l)})||_{\mathrm F}]$$

</div>

Where:
- **x⁽ˡ⁾**: input to l-th pack
- **P_q⁽ˡ⁾**: quantized pack output
- **P⁽ˡ⁾**: full-precision pack output

## **Key Advantages**

<div class="compact">

- **Adaptive granularity**: Different pack sizes enable flexible reconstruction
- **Cross-block dependencies**: Joint optimization within packs
- **Accurate quantization parameters**: Better parameter estimation through coupling

</div>

---

# Experimental Results

## **Main Results: Image Classification**

<div class="compact">

| Model | Bit-width | BRECQ | QDrop | PD-Quant | **Pack-PTQ** |
|-------|-----------|-------|--------|----------|-------------|
| ResNet18 | W3/A3 | 45.2% | 50.1% | 52.4% | **66.7%** |
| ViT-S | W3/A3 | 0.4% | 12.3% | 28.7% | **55.6%** |
| DeiT-S | W3/A3 | 8.1% | 15.2% | 31.2% | **58.3%** |

</div>

## **3D Point Cloud Classification**

<div class="compact">

- **PointNet**: 85.2% → 82.1% (W4/A4)
- **PointNet++**: 88.4% → 85.7% (W4/A4)
- Minimal accuracy degradation with aggressive quantization

</div>

---

# Ablation Study Results

<div class="compact">

## **Component Analysis (W3/A3)**

| Method | Random Pack | HAda Pack | Mixed-Precision | ResNet18 | ViT-S |
|--------|-------------|-----------|----------------|----------|--------|
| Baseline | ❌ | ❌ | ❌ | 56.9% | 0.4% |
| Random | ✅ | ❌ | ❌ | 62.8% | 35.5% |
| **HAda** | ❌ | ✅ | ❌ | 64.5% | **47.7%** |
| Mixed-Prec | ❌ | ❌ | ✅ | 56.8% | 40.4% |
| **Ours** | ❌ | ✅ | ✅ | **66.7%** | **55.6%** |

</div>

<div class="highlight">

**Key Finding**: Hessian-guided adaptive packing provides +11.8% improvement over random packing for ViT-S

</div>

---

# Efficiency Analysis

## **Training Time Performance**

<div class="compact">

| Model Type | Model | Execution Time |
|------------|-------|----------------|
| **CNN** | ResNet18 | 0.79 hours |
| | MobileNetV2 | 1.80 hours |
| | MNasNetx2 | 2.25 hours |
| **ViT** | ViT-S | 2.31 hours |
| | DeiT-S | 2.27 hours |
| | Swin-S | 6.82 hours |

</div>

**Pack-PTQ demonstrates practical efficiency for deployment**

---

# Key Contributions

## **Novel Approach to PTQ**

<div class="compact">

1. **Hessian-guided adaptive packing**: Automatic block clustering based on importance scores

2. **Pack-based mixed-precision**: Sensitivity-aware bit allocation for different packs

3. **Cross-block dependency preservation**: Joint optimization within packs captures block interactions

4. **Comprehensive evaluation**: 2D image + 3D point cloud tasks across diverse architectures

</div>

<div class="highlight">

**Impact**: Significant performance improvements in low-bit quantization scenarios while maintaining computational efficiency

</div>

---

# Visualization: Pack Formation

## **Learned Pack Structure**

<div class="compact">

**Observation from experiments:**
- **Early blocks cluster together**: Form single large packs
- **Later blocks**: More granular packing
- **Architecture-dependent patterns**: Different for CNNs vs ViTs

**Insight**: Early network layers are more tightly coupled and benefit from joint optimization

</div>

<div class="highlight">

**Pack visualization shows intuitive block groupings that align with network semantics**

</div>

---

# Comparison with State-of-the-Art

## **Superior Performance Across Tasks**

<div class="compact">

**Image Classification (ImageNet):**
- Consistent improvements over BRECQ, QDrop, PD-Quant
- Particularly strong on Vision Transformers (ViT, DeiT)

**Point Cloud Classification (ModelNet40):**
- Maintains high accuracy with aggressive quantization
- Demonstrates generalizability beyond 2D vision

**Low-bit Quantization (W3/A3):**
- Up to 55.6% accuracy vs. 0.4% baseline for ViT-S
- Breakthrough performance in challenging scenarios

</div>

---

# Future Directions

## **Potential Extensions**

<div class="compact">

1. **Complex vision tasks**: Object detection, semantic segmentation
2. **Efficient pack reconstruction**: Reduce computational overhead
3. **Hardware-aware optimization**: Tailor packing for specific accelerators
4. **Dynamic packing**: Adaptive pack formation during deployment

</div>

## **Theoretical Advances**

<div class="compact">

- Better Hessian approximation methods
- Theoretical analysis of optimal pack sizes
- Convergence guarantees for pack-wise reconstruction

</div>

---

# Conclusion

## **Pack-PTQ: A New Paradigm for PTQ**

<div class="highlight">

**Core Innovation**: Moving from block-wise to pack-wise reconstruction enables better preservation of cross-block dependencies in neural networks

</div>

## **Key Achievements**

<div class="compact">

- **Hessian-guided adaptive packing**: Automatic, principled block clustering
- **Mixed-precision optimization**: Sensitivity-aware bit allocation  
- **Strong empirical results**: Significant improvements across diverse tasks and architectures
- **Practical efficiency**: Reasonable training times for real-world deployment

</div>

**Pack-PTQ establishes a new foundation for effective low-bit neural network quantization** 