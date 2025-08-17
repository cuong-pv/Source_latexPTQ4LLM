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

# DL-QAT: Weight-Decomposed Low-Rank QAT
## Parameter-Efficient Quantization-Aware Training for LLMs

### Wenjin Ke, Zhe Li, Dong Li, Lu Tian, Emad Barsoum
#### Advanced Micro Devices, Inc.

---

# The Problem: QAT vs PTQ Trade-offs

## **Post-Training Quantization (PTQ) Limitations**

<div class="compact">

- **Struggles at low-bit levels**: Especially in downstream tasks
- **Accuracy degradation**: Significant loss with aggressive quantization
- **Limited adaptability**: Fixed calibration dataset approach

</div>

## **Quantization-Aware Training (QAT) Challenges**

<div class="compact">

- **Computational expense**: Requires full model fine-tuning
- **Resource intensive**: Significant training data and time requirements
- **Memory overhead**: High GPU memory usage for large models

</div>

<div class="highlight">

**The Gap**: Need for efficient QAT that combines benefits of both approaches while minimizing computational cost

</div>

---

# Current Approach Problems

## **Traditional Two-Step Process**

```
┌─────────────────┐    ┌─────────────────┐
│ Step 1:         │    │ Step 2:         │
│ Fine-tune       │ ── │ Apply PTQ       │
│ FP32 Model      │    │ to Fine-tuned   │
│ on Task         │    │ Model           │
└─────────────────┘    └─────────────────┘
```

**Problems**:
- **Cumbersome process**: Two separate optimization stages
- **Accuracy loss**: PTQ degrades fine-tuned performance
- **Suboptimal**: Not end-to-end optimized

## **Direct QAT Approach**

<div class="highlight">

**Prohibitive cost**: Full parameter fine-tuning for quantization awareness requires massive computational resources

</div>

---

# DL-QAT: Core Innovation

## **Weight-Decomposed Low-Rank Quantization-Aware Training**

<div class="compact">

**Key insight**: Decompose quantized weight optimization into two processes:

1. **Group-specific magnitude training**: Scale adjustment for quantization groups
2. **Weight fine-tuning in quantization space**: LoRA-based weight refinement

</div>

<div class="formula">

$$W_q = m \times (W_0 + \alpha BA)_q = m \times (s \times \widetilde{(W_0 + \alpha BA)} + b)$$

</div>

<div class="compact">

Where:
- **m**: Group-specific magnitude (learnable scaling factor)
- **W₀**: Frozen pre-trained weights
- **A, B**: Low-rank LoRA matrices (trainable)
- **s, b**: Quantization parameters (learned then fixed)

</div>

---

# LoRA Foundation

## **Low-Rank Adaptation Background**

<div class="formula">

$$W = W_0 + \alpha BA$$

</div>

<div class="compact">

Where:
- **W₀ ∈ ℝ^(C_out × C_in)**: Frozen pre-trained weights
- **A ∈ ℝ^(r × C_in)**: Low-rank matrix (trainable)
- **B ∈ ℝ^(C_out × r)**: Low-rank matrix (trainable)
- **r ≪ C_in, C_out**: Rank constraint for efficiency
- **α**: Scaling factor

</div>

## **Quantization Integration**

<div class="formula">

$$\tilde{w'} = \text{clip}\left(\left\lfloor \frac{W_0 + \alpha BA - b}{s}\right\rceil, -2^{n-1}, 2^{n-1}-1\right)$$

</div>

**Challenge**: Direct integration leads to complex optimization landscape

---

# Weight Decomposition Strategy

## **Two-Phase Optimization**

### **Phase 1: Quantization Space Initialization**

<div class="compact">

- **Learn s and b**: Establish optimal quantization range
- **Initialize from weight statistics**: s_init = (Max-Min)/(2ⁿ-1)
- **Fix after convergence**: Create stable quantization space

</div>

### **Phase 2: Decomposed Training**

<div class="compact">

**Group-specific magnitude (m)**:
- Initialized as matrix of ones
- Same dimensions as quantization groups
- Provides adaptive scaling per group

**LoRA matrices (A, B)**:
- Fine-tune within fixed quantization space
- A: Random Gaussian initialization
- B: Zero initialization

</div>

---

# Theoretical Advantages

## **Why Weight Decomposition Works**

<div class="compact">

1. **Stable quantization space**: Fixed s, b prevent optimization instability
2. **Adaptive scaling**: m allows group-level magnitude adjustment
3. **Fine-grained refinement**: LoRA matrices optimize within constraints
4. **Parameter efficiency**: Only ~1% of parameters trainable

</div>

## **Comparison with Alternatives**

<div class="highlight">

**Traditional QAT**: Updates all parameters simultaneously
**DL-QAT**: Decoupled optimization of scale and direction
**QA-LoRA**: Limited to group-wise adjustments only

</div>

## **Balanced Optimization**

<div class="compact">

- **Quantization constraints**: Maintained through fixed s, b
- **Model adaptation**: Achieved through m, A, B updates
- **Computational efficiency**: Minimal parameter overhead

</div>

---

# Experimental Setup

## **Models & Datasets**

<div class="compact">

**Models**: LLaMA-7B/13B, LLaMA2-7B/13B
**Training Dataset**: Stanford-Alpaca (52K instruction-response pairs)
**Quantization**: Group-wise (group_size=128) and per-channel
**Bit-widths**: 3-bit and 4-bit quantization

</div>

## **Training Configuration**

<div class="compact">

**Hyperparameters**:
- Batch size: 16, Learning rate: 2e-4
- Optimizer: AdamW, LoRA rank: 16
- Training iterations: 5K-10K (vs QA-LoRA consistency)
- s,b initialization: 1K iterations

**Hardware**: AMD MI-250 GPUs (64GB memory)

</div>

---

# Main Results: Group-wise Quantization

## **MMLU & Common Sense QA Performance**

<div class="compact">

| Model | Bits | Method | MMLU 0-shot | MMLU 5-shot | Common Sense Avg |
|-------|------|--------|-------------|-------------|-------------------|
| **LLaMA-7B** | 4 | QA-LoRA | 37.9% | 38.5% | 60.8% |
| | 4 | **DL-QAT** | **40.5%** | **39.9%** | **63.4%** |
| | 3 | QA-LoRA | 32.2% | 32.9% | 59.3% |
| | 3 | **DL-QAT** | **36.4%** | **33.9%** | **61.1%** |
| **LLaMA2-7B** | 4 | QA-LoRA | 42.5% | 44.8% | 61.3% |
| | 4 | **DL-QAT** | **44.6%** | **45.0%** | **63.6%** |
| | 3 | QA-LoRA | 37.9% | 37.9% | 58.3% |
| | 3 | **DL-QAT** | **40.5%** | **39.4%** | **60.9%** |

</div>

<div class="highlight">

**Key Improvements**: +4.2% MMLU, +2.6% Common Sense QA on average across different settings

</div>

---

# Channel-wise Quantization Results

## **Comparison with State-of-the-Art**

<div class="compact">

| Model | Method | W-A-KV | WikiText-2 PPL | Common Sense Avg |
|-------|--------|--------|----------------|-------------------|
| **LLaMA-7B** | Full Precision | 16-16-16 | 5.68 | 70.5% |
| | QA-LoRA | 4-16-16 | 11.1 | 64.7% |
| | LLM-QAT | 4-16-16 | - | 68.6% |
| | **DL-QAT** | 4-16-16 | **6.7** | **68.7%** |
| | SmoothQuant | 4-8-8 | - | 65.2% |
| | LLM-QAT | 4-8-8 | - | 68.2% |
| | **DL-QAT** | 4-8-8 | **6.7** | **69.4%** |

</div>

## **Key Achievements**

<div class="highlight">

- **Lower perplexity** than LLM-QAT across all settings
- **Competitive accuracy** with full QAT methods
- **Dramatically reduced training cost** (~1/30th training time)

</div>

---

# Efficiency Analysis

## **Parameter & Memory Usage**

<div class="compact">

| Model | Config | Trainable Params | GPU Memory | Speed (s/iter) |
|-------|--------|------------------|------------|----------------|
| **LLaMA-7B** | Group-wise | 71M (1.0%) | 32.5GB | 3.33s |
| | Per-channel | 41M (0.6%) | 31.8GB | 3.24s |
| | W-A-KV | 41M (0.6%) | 33.1GB | 3.91s |
| **LLaMA-13B** | Group-wise | 162M (1.2%) | 60.4GB | 6.26s |
| | Per-channel | 65M (0.5%) | 58.7GB | 6.09s |
| | W-A-KV | 65M (0.5%) | 62.8GB | 7.04s |

</div>

## **Training Throughput**

<div class="compact">

- **LLaMA-7B**: 17,669 samples/hour
- **LLaMA-13B**: 9,458 samples/hour
- **Memory efficient**: Fits in 64GB GPU memory
- **Scalable**: Consistent efficiency across model sizes

</div>

---

# Ablation Study: Component Analysis

## **Effect of Magnitude Term and Quantization Strategy**

<div class="compact">

| Setting | Magnitude m | Clipping Strategy | Learnable Params | 4-bit | 3-bit |
|---------|-------------|-------------------|------------------|-------|-------|
| 1 | ❌ | MinMax | A,B | 69.7% | 67.5% |
| 2 | ❌ | Learn then fix | s,b then A,B | 70.4% | 66.7% |
| 3 | ❌ | Learn | s,b,A,B | 70.0% | 67.2% |
| 4 | ✅ | MinMax | m,A,B | 70.4% | 67.2% |
| **5** | ✅ | **Learn then fix** | **s,b then m,A,B** | **70.7%** | **68.3%** |
| 6 | ✅ | Learn | m,s,b,A,B | 70.0% | 67.7% |

</div>

## **Key Findings**

<div class="highlight">

- **Magnitude term m is crucial**: Consistent improvements across settings
- **Fixed quantization space works best**: Learn-then-fix outperforms adaptive
- **Decomposed optimization is superior**: Separate magnitude and direction updates

</div>

---

# Comparison with Existing Methods

## **Parameter-Efficient Fine-Tuning Approaches**

<div class="compact">

**QLoRA**: Low-bit pretrained + high-precision LoRA
- ❌ High-precision weights after merging
- ❌ No inference acceleration benefit

**QA-LoRA**: Group-wise quantization + LoRA offset
- ✅ Quantized inference capability
- ❌ Limited to group-wise granularity
- ❌ Accuracy drops with finer quantization

**DL-QAT (Ours)**: Weight decomposition + magnitude scaling
- ✅ Works with any quantization granularity
- ✅ Superior accuracy across bit-widths
- ✅ Efficient training and inference

</div>

---

# Technical Deep Dive

## **Quantization Process Detail**

<div class="compact">

**Standard quantization**:

</div>

<div class="formula">

$$\tilde{w} = \text{clip}\left(\left\lfloor \frac{W - b}{s}\right\rceil, -2^{n-1}, 2^{n-1}-1\right)$$
$$W_q = s \times \tilde{w} + b$$

</div>

<div class="compact">

**DL-QAT quantization**:

</div>

<div class="formula">

$$W_q = m \times (s \times \widetilde{(W_0 + \alpha BA)} + b)$$

</div>

## **Training Algorithm**

<div class="compact">

1. **Initialize**: s, b from weight statistics; m as ones; A random, B zero
2. **Phase 1**: Optimize s, b for 1K iterations, then freeze
3. **Phase 2**: Jointly optimize m, A, B with STE gradients
4. **Inference**: Merge and quantize final weights

</div>

---

# Advantages Over Full QAT

## **Computational Comparison**

<div class="compact">

**LLM-QAT (Full QAT)**:
- Trains all 7B parameters
- Requires full forward/backward passes
- High memory and time consumption
- Complex optimization landscape

**DL-QAT (Ours)**:
- Trains <1% of parameters
- Focused optimization scope
- 30x faster convergence
- Stable training dynamics

</div>

## **Performance Comparison**

<div class="highlight">

**Perplexity**: DL-QAT achieves lower WikiText-2 perplexity than LLM-QAT
**Accuracy**: Competitive or superior common sense QA performance
**Efficiency**: Dramatically reduced computational requirements

</div>

---

# Real-world Impact

## **Deployment Benefits**

<div class="compact">

**Memory efficiency**: 
- Models fit in smaller GPU memory
- Reduced inference costs
- Edge device deployment feasibility

**Training efficiency**:
- Fast model adaptation to new tasks
- Reduced computational infrastructure needs
- Shorter development cycles

**Scalability**:
- Consistent efficiency across model sizes
- Compatible with existing LoRA ecosystems
- Easy integration with deployment pipelines

</div>

## **Industry Applications**

<div class="compact">

- **Cloud serving**: Cost-effective LLM deployment
- **Edge computing**: Mobile and IoT applications
- **Research**: Accessible experimentation with quantized models
- **Production**: Rapid task-specific model development

</div>

---

# Future Directions

## **Technical Extensions**

<div class="compact">

1. **Advanced magnitude strategies**: Layer-specific or adaptive magnitude terms
2. **Mixed-precision optimization**: Different bit-widths per component
3. **Hardware-aware quantization**: Target-specific optimizations
4. **Dynamic quantization**: Runtime adaptive bit allocation

</div>

## **Broader Applications**

<div class="compact">

1. **Multi-modal models**: Vision-language model quantization
2. **Specialized domains**: Scientific, medical, legal LLMs
3. **Continual learning**: Efficient adaptation to new tasks
4. **Federated learning**: Resource-constrained distributed training

</div>

## **Research Opportunities**

<div class="compact">

- Theoretical analysis of decomposed optimization
- Automatic architecture search for quantization
- Integration with other compression techniques

</div>

---

# Related Work Context

## **Position in PEFT Landscape**

<div class="compact">

**LoRA variants**:
- **AdaLoRA**: Adaptive rank via SVD
- **PLoRA**: Progressive low-rank accumulation
- **DoRA**: Direction and magnitude decomposition

**DL-QAT contribution**: Extends DoRA's decomposition to quantization domain

</div>

## **Quantization Method Classification**

<div class="compact">

**PTQ methods**: GPTQ, SmoothQuant, QuaRot
- Fast but limited accuracy at low bits

**QAT methods**: LLM-QAT, traditional QAT
- High accuracy but expensive training

**Hybrid approaches**: QLoRA, QA-LoRA, DL-QAT
- Balance between efficiency and performance

</div>

---

# Experimental Validation

## **Comprehensive Evaluation**

<div class="compact">

**Benchmarks tested**:
- **MMLU**: 0-shot and 5-shot performance
- **Common sense QA**: 7 tasks (ARC, BoolQ, HellaSwag, etc.)
- **Language modeling**: WikiText-2 perplexity
- **Quantization settings**: 3-bit, 4-bit across granularities

**Models evaluated**:
- LLaMA family: 7B, 13B parameters
- LLaMA2 family: 7B, 13B parameters
- Consistent improvements across all combinations

</div>

## **Statistical Significance**

<div class="highlight">

**Reproducible results**: Multiple runs with consistent improvements
**Broad applicability**: Success across different model architectures
**Scalable performance**: Benefits increase with quantization aggressiveness

</div>

---

# Conclusion

## **DL-QAT: A New Paradigm for Efficient QAT**

<div class="highlight">

**Core Innovation**: Weight decomposition into magnitude scaling and direction refinement enables efficient quantization-aware training with <1% parameter overhead

</div>

## **Key Achievements**

<div class="compact">

1. **Superior accuracy**: Outperforms existing parameter-efficient QAT methods
2. **Computational efficiency**: 30x faster than full QAT approaches
3. **Practical applicability**: Works across bit-widths and quantization granularities
4. **Easy integration**: Compatible with existing LoRA and quantization ecosystems
5. **Proven scalability**: Consistent benefits across model sizes and tasks

</div>

## **Impact**

**DL-QAT makes high-quality quantized LLMs accessible with minimal computational resources, enabling broader deployment of compressed models in resource-constrained environments**

---

# Summary: Technical Contributions

## **Novel Methodology**

<div class="compact">

1. **Weight decomposition**: Separate optimization of magnitude and direction
2. **Stable quantization space**: Learn-then-fix strategy for s, b parameters
3. **Group-specific scaling**: Learnable magnitude term for adaptive scaling
4. **LoRA integration**: Efficient fine-tuning within quantization constraints

</div>

## **Empirical Validation**

<div class="compact">

- **+4.2% MMLU improvement** over QA-LoRA baseline
- **Lower perplexity** than full QAT methods (LLM-QAT)
- **30x training speedup** compared to traditional QAT
- **<1% trainable parameters** for competitive performance

</div>

## **Practical Value**

**DL-QAT bridges the gap between PTQ efficiency and QAT accuracy, making quantization-aware training practical for large-scale deployment scenarios** 