---
marp: true
theme: default
paginate: true
style: |
  section {
    font-size: 28px;
  }
  h1 {
    color: #2563eb;
    border-bottom: 3px solid #2563eb;
  }
  h2 {
    color: #dc2626;
  }
  .two-columns {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 40px;
  }
  .highlight {
    background: #fef3c7;
    padding: 10px;
    border-radius: 8px;
    border-left: 4px solid #f59e0b;
  }
---

# Summary of Quantization and Compression Works
## A Comprehensive Overview of Large Language Model Optimization

---

# MagR: Weight Magnitude Reduction

## **Key Contribution**
- **Non-linear preprocessing** technique to reduce weight magnitudes without inference overhead
- Uses **ℓ∞-regularized optimization** to minimize maximum weight magnitude while preserving layer outputs

## **Main Proposed Methods**
- **Channel-wise ℓ∞-regularized least squares** optimization problem
- **Proximal gradient descent algorithm** with ℓ1-ball projections
- **No post-processing required** - eliminates inference overhead unlike linear transformation methods
---
# MagR: Weight Magnitude Reduction
## **Key Results**
- INT2 weight quantization: **5.95 WikiText2 perplexity** on LLaMA2-70B
- Preprocessing time: **15 min for 7B**, **3.5 hr for 70B** model

---

# AWQ: Activation-aware Weight Quantization

## **Key Contribution**
- **Only 1% salient weights** need protection to maintain quantization performance
- **Activation statistics** (not weight magnitudes) determine weight importance
- **Hardware-friendly** approach avoiding mixed-precision quantization

## **Main Proposed Methods**
- **Salient channel identification** based on activation magnitude
- **Mathematical scaling transformation** to protect important weights
- **Equivalent transformation** that scales salient channels without hardware overhead

---

# AWQ: Activation-aware Weight Quantization

## **Key Results**
- **3× speedup** over Hugging Face FP16 on desktop/mobile GPUs
- First successful quantization of **instruction-tuned** and **multi-modal** LLMs
## **Key Results**
- **3× speedup** over Hugging Face FP16 on desktop/mobile GPUs
- First successful quantization of **instruction-tuned** and **multi-modal** LLMs
- Enables **70B Llama-2** deployment on mobile GPUs

---

# QuaRot: Outlier-Free 4-Bit Inference

## **Key Contribution**
- **Rotation-based quantization** that removes outliers from hidden states
- **End-to-end 4-bit quantization** including weights, activations, and KV cache
- **Computational invariance** - rotations don't change model outputs

## **Main Proposed Methods**
- **Hadamard rotations** applied to hidden states and feed-forward activations
- **Online softmax calculation** similar to Flash Attention for quantized KV cache
- **Per-token symmetric quantization** for activations
---
# QuaRot: Outlier-Free 4-Bit Inference
## **Key Results**
- **4-bit quantized LLaMA2-70B** with only **0.47 WikiText2 perplexity loss**
- Retains **99% zero-shot performance**
- **Lossless 6/8-bit** models without calibration data

---

# SmoothQuant: Accurate and Efficient PTQ

## **Key Contribution**
- **Smoothing transformation** to migrate quantization difficulty from activations to weights
- **W8A8 quantization** for both weights and activations
- **Hardware-efficient** design compatible with existing kernels

## **Main Proposed Methods**
- **Per-channel smoothing factor** s = max(|X|)^α / max(|W|)^(1-α)
- **Migration strength α** controls difficulty transfer (typically α=0.5)
- **Equivalent transformation** preserving mathematical correctness
---
# SmoothQuant: Accurate and Efficient PTQ
## **Key Results**
- Successfully quantizes **OPT-175B** and **BLOOM-176B** models
- **2× memory reduction** and **1.56× speedup** on A100 GPU
- Maintains accuracy on various NLP benchmarks

---

# ISQ: Integer-Only Symmetric Quantization

## **Key Contribution**
- **Integer-only arithmetic** for efficient hardware deployment
- **Symmetric quantization** avoiding zero-point overhead
- **Block-wise reconstruction** for better accuracy

## **Main Proposed Methods**
- **Symmetric uniform quantization** with learnable clipping parameters
- **Block-wise optimization** considering inter-layer dependencies
- **Integer-only matrix multiplication** kernels

---
# ISQ: Integer-Only Symmetric Quantization
## **Key Results**
- Competitive accuracy with **reduced computational overhead**
- **Hardware-friendly** deployment on edge devices

---

# squeeze: Sensitivity-Based Non-uniform Quantization

## **Key Contribution**
- **Non-uniform quantization** based on weight sensitivity analysis
- **K-means clustering** for optimal quantization point selection
- **Sensitivity-aware** allocation of quantization levels

## **Main Proposed Methods**
- **Sensitivity analysis** to identify critical weight values
- **Non-uniform k-means quantization** with sensitivity weighting
- **Adaptive bit allocation** based on layer importance
---
# squeeze: Sensitivity-Based Non-uniform Quantization
## **Key Results**
- **Better accuracy** than uniform quantization at same bit-width
- **Flexible quantization** adapting to weight distributions

---

# AffineQ: Affine Transformation Quantization

## **Key Contribution**
- **Affine transformation matrix** for weight preprocessing
- **Learnable transformation parameters** optimized during calibration
- **Orthogonal to existing methods** - can be combined with other techniques

## **Main Proposed Methods**
- **Learnable affine transformation** A·W + b before quantization
- **Joint optimization** of transformation and quantization parameters
- **Block-wise reconstruction loss** for training
---
# AffineQ: Affine Transformation Quantization
## **Key Results**
- **Consistent improvements** over baseline quantization methods
- **Complementary** to other quantization techniques

---

# OmniQuant: Omnidirectional Calibration

## **Key Contribution**
- **Learnable weight clipping** and **equivalent transformations**
- **Both weight-only and weight-activation** quantization support
- **Comprehensive calibration** approach

## **Main Proposed Methods**
- **Learnable clipping parameters** for optimal quantization ranges
- **Equivalent transformations** preserving model functionality
- **Block-wise reconstruction** with advanced optimization
---
# OmniQuant: Omnidirectional Calibration
## **Key Results**
- **State-of-the-art results** across multiple model families
- **Flexible framework** supporting various quantization schemes

---

# SpinQ: Spin-based Quantization

## **Key Contribution**
- **Novel spin-based representation** for weight quantization
- **Physics-inspired approach** to discrete optimization
- **Efficient optimization** through spin dynamics

## **Main Proposed Methods**
- **Spin glass model** for weight representation
- **Simulated annealing** optimization process
- **Discrete state optimization** with continuous relaxation
---
# SpinQ: Spin-based Quantization
## **Key Results**
- **Improved convergence** in quantization optimization
- **Better local minima avoidance** compared to traditional methods

---

# CBQ: Channel-wise Block Quantization

## **Key Contribution**
- **Channel-wise block-based** quantization approach
- **Adaptive block sizes** based on activation patterns
- **Memory-efficient** implementation

## **Main Proposed Methods**
- **Dynamic block partitioning** for different channels
- **Adaptive quantization parameters** per block
- **Memory-optimized** data layout
---
# CBQ: Channel-wise Block Quantization
## **Key Results**
- **Reduced memory fragmentation**
- **Better cache efficiency** during inference

---

# TesseraQ: Tessellation-based Quantization

## **Key Contribution**
- **Tessellation-inspired** quantization scheme
- **Multi-dimensional** quantization space partitioning
- **Progressive quantization** refinement

## **Main Proposed Methods**
- **Multi-dimensional tessellation** of weight space
- **Progressive approximation** with refinement steps
- **Adaptive resolution** based on importance
---
# TesseraQ: Tessellation-based Quantization
## **Key Results**
- **Higher quantization efficiency** through space partitioning
- **Better preservation** of model structure

---

# CherryQ: Cherry-picking Quantization

## **Key Contribution**
- **Selective quantization** of most important layers/channels
- **Cherry-picking strategy** for mixed-precision deployment
- **Performance-cost trade-off** optimization

## **Main Proposed Methods**
- **Importance scoring** for layers and channels
- **Mixed-precision allocation** based on importance
- **Dynamic quantization** decisions
---
# CherryQ: Cherry-picking Quantization
## **Key Results**
- **Optimal performance-efficiency** trade-offs
- **Flexible deployment** options for different hardware

---

# AdaLORA: Adaptive Low-Rank Adaptation

## **Key Contribution**
- **Adaptive rank allocation** in LoRA fine-tuning
- **Dynamic rank adjustment** during training
- **Parameter-efficient** fine-tuning

## **Main Proposed Methods**
- **Importance-based rank allocation**
- **Dynamic pruning** of low-importance components
- **Adaptive training** with rank scheduling
---
# AdaLORA: Adaptive Low-Rank Adaptation
## **Key Results**
- **Better parameter efficiency** than fixed-rank LoRA
- **Improved adaptation** to downstream tasks

---

# CLADO: Constrained Low-rank Approximation

## **Key Contribution**
- **Constrained optimization** for low-rank decomposition
- **Structured sparsity** preservation
- **Hardware-aware** decomposition

## **Main Proposed Methods**
- **Constrained optimization** with hardware constraints
- **Structured low-rank** approximation
- **Joint optimization** of rank and sparsity
---
# CLADO: Constrained Low-rank Approximation
## **Key Results**
- **Hardware-efficient** low-rank models
- **Better structured** approximations

---

# Summary and Future Directions

<div class="two-columns">

## **Key Trends**
- **Activation-aware** quantization (AWQ, SmoothQuant)
- **Non-linear transformations** (MagR, QuaRot)
- **Block-wise optimization** (Multiple methods)
- **Hardware-friendly** designs

## **Future Opportunities**
- **Combined approaches** leveraging multiple techniques
- **Dynamic quantization** for varying workloads
- **Edge deployment** optimization
- **Multi-modal** model quantization

</div>

<div class="highlight">
<strong>Overall Impact:</strong> These works collectively enable practical deployment of large language models on resource-constrained devices while maintaining high performance, making AI more accessible and sustainable.
</div>

---

# Thank You!

## Questions and Discussion

### Key Takeaways:
- **Multiple complementary approaches** to LLM quantization
- **Hardware-software co-design** is crucial
- **Activation patterns** are as important as weight distributions
- **Preprocessing techniques** can eliminate inference overhead
