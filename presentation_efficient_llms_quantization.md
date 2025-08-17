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

# Efficient Large Language Models Through Quantization


**QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (NeurIPS 2024)**

**FlatQuant: Flatness Matters for LLM Quantization (ICML 2025)**


---

<!-- # The Era of Large Language Models

## Revolutionary Capabilities and Growing Demands

<div class="two-columns">
<div>

### LLM Achievements:
- **Language Understanding**: Near-human performance on complex tasks
- **Code Generation**: Automated programming assistance
- **Reasoning**: Multi-step problem solving
- **Multimodal**: Text, image, and audio integration
- **Emergent Abilities**: Capabilities arising from scale

### Model Scale Evolution:
- **GPT-3**: 175B parameters (2020)
- **PaLM**: 540B parameters (2022) 
- **GPT-4**: Estimated 1.7T parameters (2023)
- **Claude-3**: Frontier-scale models
- **Gemini Ultra**: Multimodal large-scale

</div>
<div>

### Applications Driving Adoption:
- **Enterprise**: Customer service, content generation
- **Education**: Tutoring, personalized learning
- **Healthcare**: Medical assistance, drug discovery
- **Research**: Scientific writing, data analysis
- **Creative**: Art, music, story generation

### Market Impact:
- **Industry Transformation**: AI-first companies
- **Productivity Gains**: Automation of knowledge work
- **Economic Value**: Trillions in potential value creation
- **Accessibility**: Democratization of AI capabilities

</div>
</div>

<div class="highlight">Key Insight: LLMs represent a paradigm shift in AI, but their efficiency is critical for widespread deployment and sustainable growth.</div>

--- -->

# The LLM Efficiency Challenge

<div class="two-columns">
<div>

### Key Challenges:
- **Memory Requirements**: LLMs require massive GPU memory (e.g., LLaMA-7B needs 14GB)
- **Computational Cost**: High inference latency for real-time applications
- **Deployment Constraints**: Limited resources in edge devices and mobile platforms
- **Energy Consumption**: Significant power requirements for large-scale deployment

</div>
<div>

### Low-bit Quantization Solution:
- **Weight Compression**: Reduce from FP32/16 to INT4/8
- **Activation Quantization**: Dynamic/static quantization strategies
- **Memory Efficiency**: Up to 4-8× memory reduction
- **Throughput Improvement**: Significant acceleration potential

</div>
</div>

---


# 💡 Quantization as the Key Solution

<div class="two-columns">
<div>

### What is Quantization?



**Definition**: Reducing the precision of model parameters and activations from high-precision (FP32/FP16) to low-precision (INT8/INT4) representations.

<div class="formula"> 

$$x_q = \text{clamp}\left(\text{round}\left(\frac{x}{s}\right) + z, q_{\min}, q_{\max}\right)$$

Where: $s$ = scaling factor, $z$ = zero point, $[q_{\min}, q_{\max}]$ = quantization range
</div>

### Types of Quantization:
- **Post-Training Quantization (PTQ)**: Quantize pre-trained models
- **Quantization-Aware Training (QAT)**: Train with quantization in the loop

</div>
<div>

### Benefits of Quantization:

**Memory Reduction**:
- **4× reduction**: FP16 → INT4
- **8× reduction**: FP32 → INT4
- **Practical Impact**: 70B model: 140GB → 35GB

**Speed Improvement**:
- **Hardware Acceleration**: INT operations faster than FP
- **Memory Bandwidth**: 4× less data movement
- **Cache Efficiency**: More data fits in cache

**Cost Reduction**:
- **Infrastructure**: Fewer GPUs needed
- **Energy**: Lower power consumption
- **Deployment**: Broader hardware compatibility

</div>
</div>

<!-- ---

# The Outlier Problem in LLM Quantization

## Why Naive Quantization Fails


### Outlier Characteristics:

**Magnitude Disparity**:
- Outliers can be 100× larger than typical values
- Few channels (~1%) contain most outliers
- Persistent across layers and tokens
- Dominate quantization range

**Impact on Quantization**:
- Force wide quantization ranges
- Waste quantization levels on outliers
- Degrade precision for normal values
- Cause significant accuracy loss





--- -->

---

# 🎯 Motivation: The Outlier Problem

## LLM Quantization Challenges
- **Memory & Compute**: LLMs require significant resources during prefill phase
- **Activation Outliers**: Large magnitude elements make quantization difficult
- **Mixed Precision**: Previous methods keep outliers in higher precision

## The Core Issue
<div class="two-columns">

**Traditional Approach (❌)**
- Identify outlier features with calibration
- Keep outliers in FP16/higher precision
- Complex mixed-precision implementations

**QuaRot Insight (✅)**
- **Eliminate outliers entirely through rotation**
- Apply computational invariance
- Enable uniform 4-bit quantization

</div>

<div class="highlight">Key Goal: Outlier-free 4-bit inference for all weights, activations, and KV cache</div>

---

---

# 🔍 Problem: Activation Outliers Everywhere

## Outlier Distribution Analysis

<div class="center">

<img src="QuaRot.png" alt="Activation Outlier Distribution and QuaRot Effect" width="600"/>



</div>

## Why outliers are problematic?
- **Quantization Error**: Outliers dominate quantization range
- **Mixed Precision**: Hardware-inefficient implementations
- **Memory Overhead**: Additional storage for outlier indices
- **Performance Impact**: Complex kernels for different precisions



---

# 🔧 QuaRot: Advanced Technical Details

## Handling Complex Transformer Components

<div class="two-columns">
<div>

### FFN Rotation Strategy:

<div class="formula">
**Feed-Forward Networks**:
$$\text{FFN}(\mathbf{x}) = \mathbf{W}_{\text{down}} \sigma(\mathbf{W}_{\text{up}} \mathbf{x})$$

**Down-Projection Rotation**:
$$\mathbf{W}_{\text{down}} \leftarrow \mathbf{W}_{\text{down}} \mathbf{H}_{d_{\text{ffn}}}$$

**Online Application**:
$$\text{FFN}(\mathbf{x}) = \mathbf{W}_{\text{down}}' \mathbf{H}_{d_{\text{ffn}}} \sigma(\mathbf{W}_{\text{up}} \mathbf{x})$$

**Complexity**: $O(d_{\text{ffn}} \log d_{\text{ffn}})$ per token
</div>

### RoPE Compatibility:
- **Challenge**: Position-dependent rotations in keys/queries
- **Solution**: Block-diagonal rotations that commute with RoPE
- **Result**: Maintains positional encoding while enabling quantization

</div>
<div>

### Multi-Head Attention:

<div class="formula">
**Per-Head Value Rotation**:
$$\mathbf{W}_v^{(h)} \leftarrow \mathbf{W}_v^{(h)}\mathbf{H}_{d_h}$$
$$\mathbf{W}_{\text{out}}^{(h)} \leftarrow \mathbf{H}_{d_h}\mathbf{W}_{\text{out}}^{(h)}$$

**Block-Diagonal Structure**:
$$\mathbf{H}_{\text{heads}} = \text{diag}(\mathbf{H}_{d_h}, \mathbf{H}_{d_h}, ..., \mathbf{H}_{d_h})$$
</div>

### KV Cache Quantization:

**Memory Challenge**: KV cache grows with sequence length
<div class="formula">
$$\text{Memory}_{\text{KV}} = 2 \times \text{layers} \times \text{heads} \times d_h \times \text{seq\_len}$$
</div>

**QuaRot Solution**: Apply rotation to eliminate outliers in cached keys/values, enabling uniform 4-bit quantization.

**Memory Reduction**: 4× compared to FP16 KV cache

</div>
</div>

---

# 📊 FlatQuant: Flatness Matters for Quantization

**Learnable Affine Transformations for Optimal Distributions**

<div class="two-columns">
<div>

### Core Insight:

<div class="highlight">Key Observation: Existing methods (per-channel scaling, Hadamard) still leave steep and dispersed distributions that are suboptimal for quantization.</div>

**Solution**: Learn **layer-specific affine transformations** that explicitly optimize for **flatness**.

### Mathematical Framework:

<div class="formula">
**Linear Layer Transformation**:
$$\mathbf{Y} = (\mathbf{X} \text{diag}(\mathbf{c}) \mathbf{P}) (\mathbf{P}^{-1} \text{diag}(\mathbf{c})^{-1} \mathbf{W}^\top)$$

**Optimization Objective**:
$$\mathbf{P}^*, \mathbf{c}^* = \arg\min_{\mathbf{P}, \mathbf{c}} \| \mathbf{Y} - \mathcal{Q}(\mathbf{X}') \mathcal{Q}(\mathbf{W}') \|_F^2$$

Where $\mathbf{X}' = \mathbf{X} \text{diag}(\mathbf{c}) \mathbf{P}$, $\mathbf{W}' = \mathbf{P}^{-1} \text{diag}(\mathbf{c})^{-1} \mathbf{W}^\top$
</div>

</div>
<div>

### Kronecker Decomposition:

<div class="formula">
**Efficiency Challenge**: Direct optimization of $\mathbf{P} \in \mathbb{R}^{d \times d}$ requires $O(d^2)$ parameters.

**Solution**: $\mathbf{P} = \mathbf{P}_1 \otimes \mathbf{P}_2$

**Parameter Reduction**:
- **Full Matrix**: $d^2$ parameters
- **Kronecker**: $n_1^2 + n_2^2$ parameters  
- **Optimal**: When $n_1 = n_2 = \sqrt{d}$, reduces to $2d$ parameters

**Example** (LLaMA-3-70B, $d = 8192$):
- **Full**: 67M parameters per layer
- **Kronecker**: 8K parameters per layer  
- **Reduction**: 8000× fewer parameters!
</div>

### Efficient Implementation: 
Transform via reshape operations using the vec-Kronecker identity.

</div>
</div>

---

# ⚙️ FlatQuant: Implementation and Optimization

## From Theory to Practical System

<div class="two-columns">
<div>

### Efficient Transformation:

<div class="formula">
**Vec-Kronecker Identity**:
$$(\mathbf{P}_1 \otimes \mathbf{P}_2) \text{vec}(\mathbf{X}) = \text{vec}(\mathbf{P}_2 \mathbf{X} \mathbf{P}_1^\top)$$

**Algorithm**:
1. **Reshape**: $\mathbf{x} \rightarrow \mathbf{X} \in \mathbb{R}^{n_2 \times n_1}$
2. **Right multiply**: $\mathbf{X} \mathbf{P}_1^\top$  
3. **Left multiply**: $\mathbf{P}_2 (\mathbf{X} \mathbf{P}_1^\top)$
4. **Vectorize**: Result back to $\mathbb{R}^{d}$

**Complexity**: $O(d^{1.5})$ vs $O(d^2)$ for full matrix
</div>

### Calibration Process:
- **Data Requirements**: 512-1024 representative samples
- **Time**: 2-6 hours for large models
- **Optimization**: Layer-wise gradient-based learning
- **Convergence**: Fast and stable across models

</div>
<div>

### Fused Kernel Design:

**Single Kernel Integration**:
All operations fused into one CUDA kernel:
1. Per-channel scaling
2. Kronecker transformation (via reshape)
3. Adaptive clipping  
4. Quantization
5. Matrix multiplication (INT4)

**Benefits**:
- **Memory**: Eliminates intermediate transfers
- **Throughput**: Maximizes hardware utilization
- **Overhead**: <5% additional compute cost

### Flatness Analysis:

<div class="formula">
**Range Reduction** (LLaMA-3-70B):
- **Before**: [−127.3, 89.4] → Range = 216.7
- **After**: [−8.2, 7.9] → Range = 16.1  
- **Improvement**: 13.5× range reduction

**Variance Reduction**: 11× standard deviation reduction
</div>

</div>
</div>

---

# 📈 Comparative Results: QuaRot vs FlatQuant

## Performance Analysis Across Different Scenarios

<div class="two-columns">
<div>

### QuaRot Results:

**LLaMA-2 Family (4-bit W+A+KV)**:

| **Model** | **FP16 PPL** | **QuaRot PPL** | **Δ PPL** |
|-----------|--------------|----------------|-----------|
| 7B | 5.12 | 5.59 | +0.47 |
| 13B | 4.57 | 4.96 | +0.39 |  
| 70B | 3.31 | 3.78 | +0.47 |

**Zero-Shot Performance**: 99% retention average
**Memory**: 4× reduction (weights + activations + KV)
**Speed**: 2.1× prefill, 1.8× decode speedup

### Key Advantages:
- **True end-to-end**: All components in 4-bit
- **No calibration**: Works without data for 6/8-bit
- **Mathematical rigor**: Exact computational equivalence

</div>
<div>

### FlatQuant Results:

**LLaMA-3 Family (W4A4)**:

| **Model** | **Method** | **Accuracy Drop** | **Speedup** |
|-----------|------------|-------------------|-------------|
| 8B | FlatQuant | 0.8% | 2.1× |
| | SpinQuant | 3.2% | 1.9× |
| 70B | FlatQuant | **0.9%** | **2.3×** |
| | SpinQuant | 8.4% | 2.0× |

**SOTA Achievement**: 7.5% improvement over SpinQuant
**Prefill**: 2.3× speedup, **Decode**: 1.7× speedup

### Key Advantages:
- **SOTA accuracy**: Best W4A4 results reported
- **Learnable**: Adapts to each layer's characteristics
- **Practical**: Hours of calibration vs architectural changes

</div>
</div>

---

# 🔍 Technical Comparison: QuaRot vs FlatQuant

## Different Approaches to the Same Challenge

<div class="two-columns">
<div>

### QuaRot Approach:

**Philosophy**: Mathematical equivalence through rotation
**Method**: Computational invariance with orthogonal transforms

**Advantages**:
- **Exact preservation**: No approximation in transformation
- **End-to-end**: KV cache + activations + weights
- **Architecture-aware**: Designed for Transformer properties
- **No calibration**: Works out-of-the-box for higher bits

**Challenges**:
- **Runtime overhead**: Online Hadamard transforms
- **Architecture dependency**: Requires RMSNorm and specific structures
- **Complex implementation**: Multiple transformation points

</div>
<div>

### FlatQuant Approach:

**Philosophy**: Explicit optimization for flat distributions  
**Method**: Learnable affine transformations per layer

**Advantages**:
- **SOTA accuracy**: Best reported W4A4 results
- **Learnable**: Adapts to each layer's specific characteristics
- **Efficient**: Kronecker decomposition for scalability
- **System-friendly**: Fused kernels with minimal overhead

**Challenges**:
- **Calibration required**: Needs representative data
- **Training time**: Hours of optimization per model
- **Memory overhead**: Additional transformation parameters

</div>
</div>

<div class="highlight">
Complementary Approaches: Both methods address the outlier problem through different mathematical principles:
• QuaRot: Orthogonal energy redistribution
• FlatQuant: Learned distribution flattening
</div>

---

# 🚀 Implementation Considerations

## Practical Deployment Guidelines

<div class="two-columns">
<div>

### When to Choose QuaRot:

**Best for**:
- **End-to-end 4-bit**: Need KV cache quantization
- **No calibration data**: Limited representative samples
- **Mathematical guarantees**: Require exact equivalence
- **Transformer models**: RMSNorm-based architectures

**System Requirements**:
- **CUDA support**: Fast Hadamard transform kernels
- **Memory**: Additional rotation matrix storage
- **Framework**: PyTorch with custom operators

### QuaRot Implementation:
```python
from quarot import QuaRotLLaMA

model = QuaRotLLaMA.from_pretrained("llama-2-7b")
model.apply_rotations()  # Stage 1
model.quantize(bits=4)   # Stage 2
```

</div>
<div>

### When to Choose FlatQuant:

**Best for**:
- **SOTA accuracy**: Maximum performance requirements
- **W4A4 quantization**: Aggressive weight+activation compression
- **Calibration available**: Have representative data
- **System optimization**: Want minimal runtime overhead

**System Requirements**:
- **Calibration time**: 2-6 hours for parameter learning
- **GPU memory**: Sufficient for calibration process
- **Framework**: PyTorch with CUDA kernels

### FlatQuant Implementation:
```python
from flatquant import FlatQuantLLaMA

model = FlatQuantLLaMA.from_pretrained("llama-3-8b")
model.calibrate(calibration_data, bits_weight=4, bits_activation=4)
model.save_quantized("llama-3-8b-w4a4-flatquant")
```

</div>
</div>

---

# 🔮 Future Directions and Research Opportunities

## The Road Ahead for Efficient LLMs

<div class="two-columns">
<div>

### Algorithmic Advances:

**Hybrid Approaches**:
- **Combine QuaRot + FlatQuant**: Rotation for structure + learning for optimization
- **Adaptive Methods**: Dynamic quantization based on input characteristics
- **Architecture Co-design**: Models designed for efficient quantization

**Beyond 4-bit**:
- **Sub-4-bit quantization**: 2-bit and 3-bit methods
- **Mixed-bit allocation**: Optimal bit assignment across layers
- **Dynamic precision**: Adjust precision based on importance

### Theoretical Understanding:
- **Outlier origin**: Why do outliers emerge in LLMs?
- **Optimal transformations**: Mathematical frameworks for best transforms
- **Quantization limits**: Fundamental bounds on compression

</div>
<div>

### System Integration:

**Hardware Co-design**:
- **Custom silicon**: Chips optimized for quantized operations
- **Memory hierarchy**: Architecture-aware quantization
- **Tensor cores**: Full INT4/INT2 hardware acceleration

**Software Stacks**:
- **Framework integration**: Native support in PyTorch/JAX
- **Compiler optimization**: Automatic quantization passes
- **Deployment tools**: One-click quantization pipelines

### Broader Impact:
- **Democratization**: Enable LLMs on consumer hardware
- **Sustainability**: Reduce environmental footprint
- **Innovation**: New applications enabled by efficiency
- **Accessibility**: Lower costs for developing regions

</div>
</div>

---

# 🏆 Conclusion: The Quantization Revolution

## Transforming LLM Deployment Through Mathematical Innovation

<div class="two-columns">
<div>

### Key Achievements:

**Technical Breakthroughs**:
- **QuaRot**: First true end-to-end 4-bit LLM inference
- **FlatQuant**: SOTA W4A4 quantization with <1% accuracy loss
- **Mathematical Rigor**: Principled approaches to outlier elimination
- **Practical Systems**: Production-ready implementations

**Impact Metrics**:
- **4× memory reduction**: Dramatic infrastructure savings
- **2-3× speed improvement**: Better user experience
- **Maintained quality**: 99% performance retention
- **Broad applicability**: Works across model families

### Paradigm Shift:
From managing quantization challenges to **fundamentally solving** them through mathematical insight.

</div>
<div>

### Lessons Learned:

**For Researchers**:
- **Mathematical insights** drive practical breakthroughs
- **Architecture awareness** enables better solutions
- **System co-design** is essential for real impact
- **Evaluation rigor** ensures reproducible progress

**For Practitioners**:
- **Quantization is ready**: Production deployment viable
- **Method selection matters**: Choose based on constraints
- **System optimization**: Implementation details crucial
- **Continuous improvement**: Field rapidly evolving

### Future Vision:
<div class="highlight">Efficient LLMs will enable ubiquitous AI deployment, from mobile devices to data centers, making advanced language capabilities accessible to everyone while minimizing environmental impact.</div>

</div>
</div>

---

# 📚 Resources and Getting Started

## Practical Next Steps

<div class="two-columns">
<div>

### QuaRot Resources:
- **Paper**: "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs" (NeurIPS 2024)
- **Code**: `github.com/spcl/QuaRot`
- **Authors**: ETH Zurich, EPFL, Microsoft Research
- **Best For**: End-to-end 4-bit deployment

### FlatQuant Resources:
- **Paper**: "FlatQuant: Flatness Matters for LLM Quantization" (ICML 2025)
- **Code**: `github.com/ruikangliu/FlatQuant`  
- **Authors**: Huawei Noah's Ark Lab, Tsinghua University
- **Best For**: SOTA W4A4 accuracy

### Community:
- **Discord/Slack**: Active quantization communities
- **Workshops**: NeurIPS/ICML efficiency workshops
- **Competitions**: MLPerf efficiency benchmarks

</div>
<div>

### Recommended Learning Path:

1. **Start with Theory**: Understand quantization fundamentals
2. **Try Existing Tools**: Experiment with bitsandbytes, GPTQ
3. **Advanced Methods**: Implement QuaRot or FlatQuant
4. **System Optimization**: Profile and optimize for your hardware
5. **Contribute**: Join the open-source quantization ecosystem

### Key Takeaway:

<div class="highlight">
The quantization revolution is happening now. Both QuaRot and FlatQuant represent major advances that make aggressive LLM compression practical while maintaining quality.

Choose your approach based on your specific requirements, but embrace quantization as an essential tool for scalable LLM deployment.
</div>

</div>
</div>

**Thank you! Questions and Discussion Welcome.** 
**Thank you! Questions and Discussion Welcome.** 