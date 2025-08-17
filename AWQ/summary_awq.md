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

# AWQ: Activation-aware Weight Quantization
## For On-Device LLM Compression and Acceleration

**MIT, NVIDIA, Shanghai Jiao Tong University, Tsinghua University**

*Hardware-friendly low-bit weight quantization for LLMs*

---

# 🎯 Motivation: On-Device LLM Deployment

## Why On-Device LLMs Matter
- **Privacy**: Keep sensitive data local, reduce breach risk
- **Latency**: Eliminate cloud communication delays
- **Cost**: Reduce centralized infrastructure expenses
- **Availability**: Enable offline operation

## The Challenge
- **LLM Size**: GPT-3 has 175B parameters (350GB in FP16)
- **Hardware Limit**: B200 GPU has only 192GB memory
- **Edge Constraints**: Even more limited resources

<div class="highlight">Need: Efficient compression without quality loss</div>

---

# 🔍 Problem: Limitations of Existing Methods

## Current Quantization Approaches
<div class="two-columns">

**Quantization-Aware Training (QAT)**
- High training cost
- Computationally expensive
- Not practical for large models

**Post-Training Quantization (PTQ)**
- Large accuracy degradation at low bits
- GPTQ overfits calibration set
- Poor generalization to new domains

</div>

## Key Insight
<div class="formula">
Not all weights are equally important for LLM performance
</div>

**Only 0.1%-1% of weights are truly salient!**

---

# 💡 Core Discovery: Activation-Aware Importance

## Weight Importance Analysis

<div class="two-columns">

**Traditional Methods (❌)**
- Weight magnitude: `||w||`
- L2-norm based selection
- Marginal improvement over random

**AWQ Insight (✅)**
- **Activation magnitude determines importance**
- Weight channels with larger activations are more salient
- They process more important features

</div>

<div class="formula">
**Key Finding**: Protecting 1% salient weights based on activation magnitude dramatically improves quantization quality
</div>

---

# 🛠️ Method 1: Quantization Error Analysis


**Original Quantization:**<div class="formula">
$$Q(\mathbf{w}) = \Delta \cdot \text{Round}\left(\frac{\mathbf{w}}{\Delta}\right), \quad \Delta = \frac{\max(|\mathbf{w}|)}{2^{N-1}}$$
</div>

**Scaled Quantization:**<div class="formula">
$$Q(w \cdot s) \cdot \frac{x}{s} = \Delta' \cdot \text{Round}\left(\frac{ws}{\Delta'}\right) \cdot x \cdot \frac{1}{s}$$
</div>

<div class="small-text">

## Error Reduction Principle
- **Scaling factor**: $s > 1$ for salient channels
- **Error ratio**: $\frac{\Delta'}{\Delta} \cdot \frac{1}{s} < 1$ when $\Delta' \approx \Delta$
- **Result**: Smaller relative error for salient weights

</div>

---

# 🔧 Method 2: Activation-Aware Scaling Search

**Optimal Scaling Objective**<div class="formula">
$$\mathbf{s}^* = \arg\min_{\mathbf{s}} \|\|Q(\mathbf{W} \cdot \text{diag}(\mathbf{s})) (\text{diag}(\mathbf{s})^{-1} \cdot \mathbf{X}) - \mathbf{W}\mathbf{X}\|\|$$
</div>

**Simple Yet Effective Search Space**<div class="formula">
$$\mathbf{s} = \mathbf{s_X}^{\alpha}, \quad \alpha^* = \arg\min_{\alpha} \mathcal{L}(\mathbf{s_X}^{\alpha})$$
</div>

Where:
- $\mathbf{s_X}$: Average activation magnitude per channel
- $\alpha \in [0,1]$: Balance parameter (grid search)
- $\alpha = 0$: No scaling, $\alpha = 1$: Most aggressive scaling

---

# 💻 System: TinyChat Implementation

## Why AWQ Enables Speedup

<div class="two-columns">

**Memory-Bound Analysis**
- Generation stage: Arithmetic intensity ≈ 1
- Weight access dominates memory traffic
- 4-bit quantization → 4× memory reduction

**System Optimizations**
- On-the-fly weight dequantization
- SIMD-aware weight packing
- Kernel fusion (QKV, LayerNorm)
- Platform-specific optimizations

</div>

<div class="formula">
**Target**: 4× theoretical speedup from W4A16 quantization
</div>

---

# 📊 Main Results: SOTA Performance

## Language Modeling (WikiText-2 Perplexity)

| Model | Bits | RTN | GPTQ | AWQ |
|-------|------|-----|------|-----|
| LLaMA-7B | INT4 | 7.76 | 6.09 | **5.78** |
| LLaMA-13B | INT4 | 6.61 | 5.36 | **5.13** |
| LLaMA-30B | INT4 | 5.69 | 4.54 | **4.39** |
| LLaMA-65B | INT4 | 4.17 | 3.84 | **3.65** |

## Multi-Modal Performance
- **OpenFlamingo-9B**: 4.57 → 1.17 degradation (INT4)
- **LLaVA-13B**: Improved visual reasoning quality
- **VILA**: Lossless quantization on 11 VL benchmarks

---

# 🎯 Generalization: Beyond Language Modeling

## Instruction-Tuned Models
<div class="two-columns">

**Vicuna (GPT-4 Evaluation)**
- Vicuna-7B: AWQ > GPTQ > RTN
- Vicuna-13B: Consistent improvements
- Better response quality preservation

**Code & Math Tasks**
- **CodeLlama on MBPP**: 27.0% → 26.6% (INT4)
- **Llama-2 on GSM8K**: 14.2% → 13.9% (INT4)
- Minimal degradation on complex reasoning

</div>

## Multi-Modal Breakthroughs
- **First** low-bit VLM quantization study
- Cross-modal knowledge preservation
- Push-button solution for VLM deployment

---

# 🔬 Ablation Studies: Why AWQ Works

## Data Efficiency
<div class="two-columns">

**Calibration Set Size**
- AWQ: Good performance with 16 sequences
- GPTQ: Needs 192 sequences
- **10× more data efficient**

**Domain Robustness**
- Cross-domain perplexity increase:
  - AWQ: +0.5-0.6
  - GPTQ: +2.3-4.9
- Minimal overfitting to calibration set

</div>

## Component Analysis
- **Activation-based selection**: Essential for performance
- **Per-channel scaling**: Hardware-friendly protection
- **No backpropagation**: Preserves generalization

---

# ⚡ System Performance: Measured Speedup

## GPU Acceleration (RTX 4090)
| Model | FP16 (tokens/s) | AWQ (tokens/s) | Speedup |
|-------|-----------------|----------------|---------|
| LLaMA-7B | 52 | 161 | **3.1×** |
| LLaMA-13B | 35 | 108 | **3.1×** |
| Falcon-7B | 15 | 58 | **3.9×** |

## Edge Deployment
- **Jetson Orin**: 3× speedup for VILA models
- **RTX 4070 (8GB)**: LLaMA-13B at 33 tokens/s
- **Raspberry Pi 4B**: 0.7 tokens/s for 7B models

<div class="highlight">Democratizes LLM deployment across devices</div>

---

# 🏆 Key Contributions

## Algorithmic Innovations
1. **Activation-aware importance**: Use activation magnitude, not weight magnitude
2. **Mathematical scaling**: Derive error reduction through per-channel scaling
3. **Hardware-friendly design**: Avoid mixed-precision complications

## System Contributions
4. **TinyChat framework**: Efficient W4A16 inference implementation
5. **Kernel optimizations**: SIMD-aware packing, fusion techniques
6. **Cross-platform support**: GPU, CPU, mobile deployment

## Impact & Adoption
7. **Industry integration**: HuggingFace, NVIDIA TensorRT-LLM, Microsoft DirectML
8. **Research enablement**: First VLM quantization study
9. **Democratization**: 70B models on single mobile GPU

---

# 🔮 Technical Insights & Future Directions

## Key Technical Insights
<div class="two-columns">

**Fundamental Principles**
- Activation distribution reveals weight importance
- Scaling transforms preserve quantization quality
- Minimal calibration prevents overfitting

**System Design**
- Memory-bound nature of LLM inference
- Weight access dominates traffic
- On-the-fly dequantization enables speedup

</div>

## Future Research Directions
- **Extreme quantization**: INT2 with AWQ+GPTQ combination
- **Dynamic quantization**: Runtime adaptation to input
- **Multi-modal expansion**: Video, audio modalities
- **Hardware co-design**: Specialized accelerators for W4A16

---

# 📈 Visualization: AWQ's Impact

## Performance vs. Efficiency Trade-off
```
Quality (Perplexity) ↑
                     │
              FP16 ●─┐
                     │
              AWQ  ●─┤ Better quality
                     │ at same efficiency
              GPTQ ●─┤
                     │
              RTN  ●─┘
                     └─────────────→
                            4× Memory Reduction
```
<div class="small-text">

## Multi-Domain Generalization
- **Language Modeling**: ✅ SOTA across model families
- **Instruction Following**: ✅ Vicuna, CodeLlama
- **Vision-Language**: ✅ OpenFlamingo, LLaVA, VILA
- **Code Generation**: ✅ MBPP programming tasks
- **Mathematical Reasoning**: ✅ GSM8K problem solving

<div class="center blue">**AWQ: The universal quantization solution**</div> 

</div>