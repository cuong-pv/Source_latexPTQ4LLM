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

# 🎯 KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization

**Huawei Noah's Ark Lab, CUHK, Huawei Computing Product Line**

*Efficient and Nearly Lossless LLM Inference via Multi-Objective Optimization*

---

# 🎯 Motivation: The KV Cache Bottleneck

## LLM Inference Challenges
- **Memory Growth**: KV cache scales linearly with batch size & sequence length
- **Quantization Sensitivity**: Different layers exhibit varying sensitivity patterns
- **Online Overhead**: Fine-grained decisions during inference hurt performance
- K cache is more important than V cache

## The Core Issue
<div class="two-columns">

**Traditional Approach (❌)**
- Uniform precision across all layers
- Static prefix/suffix importance assumptions
- High online computational overhead

**KVTuner Insight (✅)**
- **Layer-wise sensitivity analysis**
- Offline multi-objective optimization
- Hardware-friendly coarse-grained precision

</div>


---

# 🔍 Problem: Error Accumulation in KV Quantization

**Two-Dimensional Error Propagation**<div class="formula">
$$e_i^l = f_e(\boldsymbol{e}_{i}^{1:l-1}, \boldsymbol{e}_{i-1}^{1:L}, \cdots, \boldsymbol{e}_{1}^{1:L})$$
</div>

**Error accumulation occurs across:**
- **Layer dimension**: Previous layer errors propagate forward
- **Sequence dimension**: Previous token errors affect current generation


**Quantization Formulation:**<div class="formula">
$$Q(\boldsymbol{X}) = \text{round}\left(\frac{\boldsymbol{X} - \boldsymbol{z}}{\boldsymbol{s}}\right), \quad \hat{\boldsymbol{X}} = Q(\boldsymbol{X}) \cdot \boldsymbol{s} + \boldsymbol{z}$$
</div>

Where: $\boldsymbol{z} = \min(\boldsymbol{X})$, $\boldsymbol{s} = \frac{\max(\boldsymbol{X}) - \min(\boldsymbol{X})}{2^B - 1}$

---

# 💡 Core Innovation: Key vs Value Importance

## Mathematical Foundation

**Attention Score Computation:**<div class="formula">
$$\boldsymbol{a}_i^l = \text{softmax}\left(\frac{\boldsymbol{q}_i^l {\boldsymbol{K}^l}^\top}{\sqrt{D}}\right), \quad \boldsymbol{o}_i^l = \boldsymbol{a}_i^l \boldsymbol{V}^l$$
</div>

**Error Measurements:**<div class="formula">
$$e_k^l = \text{mean}\left(\frac{|\boldsymbol{K}^l - \hat{\boldsymbol{K}}^l|}{|\boldsymbol{K}^l|}\right), \quad e_a^l = \text{mean}(|\boldsymbol{a}^l - \hat{\boldsymbol{a}}^l|)$$
</div>

---

## Empirical Evidence: Key Cache Priority

| Precision | K4V2 | K2V4 | Memory Usage |
|-----------|------|------|--------------|
| Error $e_o$ | 0.453 | 0.892 | Same |
| Performance | ✅ **Better** | ❌ Worse | Equal |

**Key Finding**: K4V2 outperforms K2V4 with identical memory footprint

---

## Theoretical Insight

**Lemma (Attention Pattern Correlation):**<div class="formula">
$\text{Only attention heads with sparse patterns demonstrate}\\
\text{consistent robustness to low-precision KV cache quantization}$
</div>

**Implications:**
- **Sparse streaming heads**: More robust to quantization errors
- **Dense retrieval heads**: Highly sensitive to key precision reduction
- **Solution**: Higher key precision for sensitive layers

## Mathematical Reasoning Example
- **FP16**: "20 - 4 - 4 = 12" → 60% ✅
- **KIVI-2**: "20 + 4 + 4 = 28" → 14% ❌
- Single token flip (+ vs -) causes catastrophic error

---

# 🛠️ Method: KVTuner Framework


**Multi-Objective Optimization:**<div class="formula">
$$\min_{\mathbf{P}}\left(f_m(\mathbf{P}), f_a(\mathbf{P})\right) \text{ s.t. } f_m(\mathbf{P}) \leq M, f_a(\mathbf{P}) \leq \Delta A$$
</div>

Where:
- $\mathbf{P} \in S^{L}$: KV precision pairs across $L$ layers
- $f_m(\mathbf{P}) = \frac{\sum(\mathbf{P})}{2L}$: Average equivalent quantization bits
- $f_a(\mathbf{P}) = A_{LLM}(KV_{half}) - A_{LLM}(KV_{\mathbf{P}})$: Accuracy loss


**Combinatorial Explosion:**<div class="formula">
$\text{Original space: } 9^L \text{ combinations}\\
\text{Llama-3.1-8B (32 layers): } 3.4 \times 10^{30} \text{ (intractable)}$
</div>

---

**Two-Level Pruning Solution:**<div class="formula">
$9^L \rightarrow S_p^G \text{ (e.g., } 3.4 \times 10^{30} \rightarrow 15,625\text{)}$
</div>

<div class="two-columns">

<div>

## Stage 1: Intra-layer Pruning
- **Pareto-optimal selection** per layer
- Typical sets: {KV8, K8V4, KV4, K4V2, KV2}
- Special layers: Include K4V8, K2V4

</div>

<div>

---

## Stage 2: Inter-layer Clustering
- **Group similar layers** by sensitivity
- **Clustering criteria**: Error patterns
- Reduces $S_p^L$ to $S_p^G$

</div>

</div>

## Calibration Strategy

<div class="highlight">Amplify KV quantization error accumulation through long-context mathematical reasoning tasks</div>

---

# ⚙️ Algorithm: Two-Stage Search Space Pruning

## Stage 1: Intra-layer Pareto Pruning

**Pareto-Optimal Selection:**<div class="formula">
$\text{Minimize both: } \{(1/\text{precision}, \text{error})\}$
</div>

**Layer-Specific Discoveries:**
- **Most layers**: {KV8, K8V4, KV4, K4V2, KV2}
- **Layer-0 (Llama-3.1-8B)**: {KV8, **K4V8**, KV4, K4V2, KV2}
- **Early layers (Qwen2.5-7B)**: {KV8, **K4V8**, KV4, **K2V4**, KV2}

---

## Stage 2: Inter-layer Clustering Algorithm

**Clustering Process:**<div class="formula">
\text{Partition by candidate sets} \rightarrow \text{Cluster by sensitivity} \rightarrow \text{Assign precision pairs}
</div>

---

**Benefits of Two-Stage Approach:**
1. **Massive reduction**: From $S_p^L$ to $S_p^G$
2. **Preserved quality**: Maintains layer-wise sensitivity information
3. **Tractable search**: Enables MOO convergence

## Calibration Dataset Design

**Error Amplification Strategy:**
- **Long-context generation**: Cross-layer error accumulation
- **Mathematical reasoning**: Minor errors → major mistakes
- **Dequantized computation**: Enable error propagation analysis

<div class="highlight">Pattern: Early layers often benefit from higher value precision (K4V8, K2V4)</div>

---

# 📊 Experimental Results: Multi-Objective Optimization

## Pareto Frontier Analysis

<div class="two-columns">

<div>

**Llama-3.1-8B-Instruct (KIVI)**
- **KVTuner-3.06-bit**: Maintains KV8 accuracy
- **KVTuner-4.91-bit**: Better than uniform KV8
- **Robust model**: Wide Pareto frontier

</div>

<div>

**Qwen2.5-7B-Instruct (Sensitive)**
- **KVTuner-3.92-bit**: Achieves KV8 accuracy
- **Uniform KV4**: ~0% accuracy (failure)
- **Critical breakthrough**: Makes low-bit viable

</div>

</div>

## Layer-Wise Precision Discovery

| Model | Special Layers | Optimal Precision Pairs |
|-------|----------------|------------------------|
| Llama-3.1-8B | Layer 0 | {KV8, **K4V8**, KV4, K4V2, KV2} |
| Qwen2.5-7B | Layers 0-3 | {KV8, **K4V8**, KV4, **K2V4**, KV2} |
| Qwen2.5-32B | Layer 63 | {KV8, K8V4, KV4, **K2V4**, KV2} |

**Insight**: Layer position correlates with optimal precision strategy

---

# 🎯 Performance Results: Mathematical & Scientific Reasoning

## Mathematical Reasoning (GSM8K)

<div class="two-columns">

<div>

**Llama-3.1-8B-Instruct**
- **FP16**: 80.38% accuracy
- **KVTuner-3.25-bit**: 79.25% accuracy
- **Loss**: <1.5% for 2.44× compression

</div>

<div>

**Qwen2.5-7B-Instruct (Sensitive)**
- **Uniform KV4**: 0.78% (failure)
- **KVTuner-3.92-bit**: 61.60% (success)
- **Breakthrough**: Low-bit quantization enabled

</div>

</div>

## Scientific Reasoning (GPQA)

| Model | FP16 | KVTuner-3.6bit | Degradation |
|-------|------|----------------|-------------|
| Llama-3.1-8B | 30.65% | **31.62%** | +0.97% ✅ |
| Mistral-7B | 28.27% | **30.52%** | +2.25% ✅ |
| Qwen2.5-3B | 31.01% | **29.98%** | -1.03% ✅ |

**Key insight**: Mixed precision often outperforms uniform precision

---

## Long Context Generation (LongBench)

**Qwen2.5-7B-Instruct Performance:**

| Method | BF16 | KV8 | KV4 | KVTuner-3.92 |
|--------|------|-----|-----|---------------|
| Accuracy | 79.56 | 79.92 | **63.43** | **79.03** |

<div class="highlight">KVTuner maintains long-context performance at ultra-low precision where uniform methods fail</div>

---

# ⚡ System Performance: Real Speedup & Memory Savings

## Throughput & Efficiency Gains

<div class="two-columns">

<div>

**KVTuner vs KIVI-KV8**
- **21.25% throughput improvement**
- **3.25-4.0-bit equivalent precision**
- **Nearly lossless compression**

**Memory Efficiency**
- 3.25-bit → **2.46× memory reduction**
- 4.0-bit → **2.0× memory reduction**

</div>

<div>

**Key vs Value Comparison**
| Config | Bits | Performance | Memory |
|--------|------|-------------|---------|
| K8V4 | 6.0 | ✅ High | Same |
| K4V8 | 6.0 | ❌ Low | Same |
| K4V2 | 3.0 | ✅ Good | Same |
| K2V4 | 3.0 | ❌ Poor | Same |

</div>

</div>

---


## Hardware-Friendly Design

**Zero Online Overhead:**
- Offline calibration → Fixed precision pairs per layer
- No dynamic decision making during inference
- Compatible with Flash Attention & vLLM
- Direct integration with existing systems

<div class="highlight">Real hardware acceleration through uniform coarse-grained computation</div>

---

# 🏆 Key Contributions & Technical Innovations

<div class="two-columns">

<div>

## Algorithmic Breakthroughs
1. **Error Accumulation Analysis**: Two-dimensional propagation modeling
2. **Layer-wise Sensitivity Discovery**: Inherent model property identification
3. **Multi-Objective Optimization**: Pareto-optimal precision search
4. **Search Space Reduction**: $9^L \rightarrow S_p^G$ tractable optimization

</div>

<div>

## System Contributions
5. **Hardware-Friendly Design**: Coarse-grained, compatible implementation
6. **Zero Online Overhead**: Offline calibration, fixed online execution
7. **Adaptive Framework**: Handles different LLM sensitivities
8. **Significant Compression**: 3.25-4.0-bit with minimal accuracy loss

</div>

</div>


## Research Impact
9. **Sensitivity Pattern Discovery**: Key cache priority over value cache
10. **MOO for Quantization**: First application to KV cache optimization
11. **Layer-Position Correlation**: Early layers need special handling

---

# 📈 Analysis: Model Sensitivity Patterns

## Robustness vs Sensitivity Classification

<div class="two-columns">

<div>

**Robust Models (Llama-3.1-8B)**
- Gradual performance degradation
- Wide Pareto frontier
- Multiple viable configurations
- Tolerant to precision reduction

</div>

<div>

**Sensitive Models (Qwen2.5-7B)**
- Sharp performance cliffs
- Narrow operating range
- Requires careful tuning
- KVTuner enables low-bit quantization

</div>

</div>

## Quantization Mode Analysis

**KIVI (per-channel-asym)**: Better for key cache outliers, more robust overall
**Per-token-asym**: Simpler implementation, KVTuner bridges performance gap

<div class="highlight">KVTuner significantly reduces the performance gap between quantization modes</div>

---

# 🔮 Attention Pattern Analysis: Mathematical Foundation

## Sparse vs Dense Head Behavior

**Streaming Heads (Sparse Attention):**<div class="formula">
$\text{Attention}_{i,j} \approx \begin{cases} 
\text{high} & \text{if } j \text{ recent} \\
\text{low} & \text{otherwise}
\end{cases}$
</div>

**Retrieval Heads (Dense Attention):**<div class="formula">
$\text{Attention}_{i,j} \text{ distributed across many positions}$
</div>

---

## Error Sensitivity Correlation

**Sparse heads**: More robust to quantization (concentrated attention patterns)
**Dense heads**: Highly sensitive to key precision (distributed attention patterns)

**Theorem (Attention Distribution Shift):**<div class="formula">
\text{Low-precision key quantization causes } |\boldsymbol{a}^l - \hat{\boldsymbol{a}}^l| \text{ to increase}\\
\text{proportionally to attention pattern density}
</div>

**Solution**: Higher key precision for dense retrieval heads in sensitive layers

---

# 🚀 Future Directions & Extensions

<div class="two-columns">

<div>

## Technical Extensions
- **Dynamic Precision**: Input-adaptive quantization
- **Sub-integer Bits**: Fine-grained precision control
- **Multi-modal Models**: Apply to vision-language models
- **Hardware Co-design**: Custom kernels for mixed patterns

</div>

<div>

## Research Opportunities
- **Cross-model Transfer**: Sensitivity pattern generalization
- **Real-time Optimization**: Online sensitivity estimation
- **Extreme Compression**: Push below 3-bit quantization
- **Training Integration**: Quantization-aware training

</div>

</div>

## Practical Impact
- **Democratization**: Efficient LLM deployment on diverse hardware
- **Cost Reduction**: Lower serving costs for LLM applications
- **Edge Deployment**: Enable mobile and IoT LLM inference
- **Scalability**: Support larger batch sizes and longer contexts

<div class="center green">

**KVTuner opens new possibilities for efficient LLM serving at scale**</div>

---

# 🎉 Conclusion

## Achievement Summary

**Technical Breakthrough:**<div class="formula">
$\text{3.25-4.0-bit mixed-precision KV cache} \rightarrow \text{21.25\% throughput gain}$
</div>

**Scientific Contributions:**
1. **Layer-wise sensitivity analysis** for KV cache quantization
2. **Multi-objective optimization** framework for precision search  
3. **Hardware-friendly design** with zero online overhead
4. **Empirical validation** across multiple LLMs and tasks

## Real-World Impact
- **Enterprise ready**: Plug-and-play integration
- **Cost effective**: Significant memory and compute savings  
- **Scalable**: Adapts to various model sizes and constraints
- **Compatible**: Works with existing inference infrastructure

<div class="center blue">

**KVTuner: Making LLM inference more efficient through smart layer-wise precision assignment**
</div>

**Code & Configurations**: https://github.com/cmd2001/KVTuner 