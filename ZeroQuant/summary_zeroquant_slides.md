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

# 🚀 ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers

<div class="author-info">
<strong>Authors:</strong> Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, Xiaoxia Wu, Conglong Li, Yuxiong He<br/>
<strong>Affiliation:</strong> Microsoft<br/>
<strong>Venue:</strong> NeurIPS 2022
</div>

---

## 🎯 Problem: Serving Large Transformers is Challenging

<div class="highlight">

**Core Challenge:** Ever-larger trained natural language models have become exceptionally challenging to serve in practice, even for powerful cloud servers, due to their prohibitive memory/computation requirements.

</div>

<div class="compact-small">

**Traditional Quantization Limitations:**
- **QAT (Quantization Aware Training):** Requires full training pipeline, original training data, and enormous compute resources
- **Existing PTQ:** Primarily focuses on computer vision and small-scale models
- **Limited Scope:** Most works don't report real latency improvements or consider quantization/dequantization overhead
- **Memory Constraints:** Knowledge distillation requires loading both teacher and student models simultaneously

**Real-World Impact:**
- BERT and GPT-style models require massive GPU memory
- Inference latency becomes bottleneck even on A100 GPUs
- Deployment costs prohibitive for practical applications

</div>

---

## 🔧 Overview: ZeroQuant End-to-End Pipeline

<div class="compact-small">
<div class="highlight">

**Key Innovation:** Complete end-to-end quantization and inference pipeline with three main components for efficient large transformer deployment

</div>
</div>

<div class="compact">

**Three Core Components:**

1. **Fine-grained Hardware-friendly Quantization:**
   - Group-wise quantization for weights
   - Token-wise quantization for activations
   - Hardware-optimized for INT8 Tensor cores

2. **Layer-by-layer Knowledge Distillation (LKD):**
   - Affordable quantization without original training data
   - Memory-efficient: only single layer overhead
   - Minimal iterations required

3. **Highly-optimized System Backend:**
   - Eliminates quantization/dequantization overhead
   - Kernel fusion techniques
   - CUTLASS INT8 GeMM implementation

</div>

---

## 📊 Fine-grained Hardware-friendly Quantization

<div class="compact">

**Group-wise Weight Quantization:**
- Weight matrix W ∈ ℝⁿˣᵐ partitioned into g groups
- Each group quantized separately for finer granularity
- Hardware constraint: Ampere Architecture WMMA tiling size
- **Result:** Much better accuracy than single-matrix quantization

**Token-wise Activation Quantization:**
- Dynamic min/max range calculation for each token
- Addresses huge variance in activation ranges for large transformers
- **Challenge:** Static quantization fails for billion-scale models
- **Solution:** Real-time quantization with optimized backend

**Hardware Optimization:**
- Designed for INT8 Tensor cores on T4/A100
- Maintains hardware acceleration properties
- Significant quantization error reduction

</div>

---

## 🎓 Layer-by-layer Knowledge Distillation (LKD)

<div class="formula-box">

**LKD Loss Function:**
```
L_LKD,k = MSE(L_k · L_{k-1} · ... · L_1(X) - L̂_k · L_{k-1} · ... · L_1(X))
```
Where L̂_k is the quantized version of layer L_k

</div>

<div class="compact">

**Key Advantages over Traditional KD:**

1. **Memory Efficiency:** No separate teacher model - uses same L₁ to L_{k-1} for both teacher/student
2. **Reduced Optimizer Overhead:** Only optimizing current layer L_k
3. **Data Independence:** No dependency on original training labels
4. **Affordable Cost:** Can use alternative datasets (Wikipedia, random data)

**Process:** Quantize network layer-by-layer, using original (unquantized) version as teacher model for current layer only

</div>

---

## ⚡ System Optimization: Quantization-Optimized Kernels

<div class="compact">

**CUTLASS INT8 GeMM:**
- Custom implementation tuned for different batch sizes
- Flexible kernel fusion capabilities vs. standard cuDNN
- Reduces kernel launching and data-movement overhead

**Kernel Fusion Techniques:**
- **Activation Quantization Fusion:** Combine with LayerNorm, bias-add, GeLU
- **Dequantization Fusion:** Integrated with custom GeMM schedule
- **Memory Bandwidth Optimization:** Eliminate read/write to main memory

**Critical Insight:** Simply converting to INT8 doesn't guarantee speedup due to quantization/dequantization overhead - requires system-level optimization

</div>

---

## 📈 Experimental Results: BERT Models

<div class="compact">

**BERT-base Results (GLUE Benchmark):**
- **W8A8 ZeroQuant:** 83.75 average (vs 77.41 standard PTQ, 83.95 FP16)
- **Cost:** 0 seconds (no activation calibration needed)
- **W4/8A8 + LKD:** 82.71 average with only 31s training cost

**BERT-large Results:**
- **W8A8 ZeroQuant:** 84.81 average (vs 73.54 standard PTQ, 85.03 FP16)
- **Speedup:** Up to 5.19x on BERT-base, 5.01x on BERT-large (A100 GPU)
- **LKD Cost:** Only 550s for BERT-large (13x cheaper than QAT)

**Key Finding:** ZeroQuant achieves near-FP16 accuracy with zero training cost for INT8 quantization

</div>

---

## 🎯 Experimental Results: GPT-Style Models

<div class="compact">

**GPT-3 350M Results (20 Zero-shot Tasks):**
- **W8A8:** 38.7 avg accuracy (vs 37.8 PTQ, 38.9 FP16), 21.7 perplexity (vs 26.2 PTQ)
- **W4/8A8 + LKD:** 36.6 avg accuracy, 31.1 perplexity (1.1 hours training)
- **Speedup:** 4.16x faster than FP16 inference

**GPT-3 1.3B Results:**
- **W8A8:** 42.3 avg accuracy (vs 40.5 PTQ, 42.4 FP16)
- **Training Cost:** 3 hours ≈ 0.02% of full pre-training cost

**Observation:** Accuracy-based tasks more tolerant to quantization than generation tasks

</div>

---

## 🌟 Scalability: Large-Scale Model Demonstrations

<div class="compact">

**GPT-J (6B Parameters):**
- **W8A8 Results:** Similar perplexity to FP16 across PTB, WikiText-2, WikiText-103
- **Speedup:** 3.67x faster inference (29.13ms → 7.94ms)

**GPT-NeoX (20B Parameters):**
- **Configuration:** W8A8/16 (FP16 for attention inputs, INT8 for rest)
- **Accuracy:** 50.4 avg (vs 50.5 FP16) on 19 zero-shot tasks
- **System Efficiency:** 5.2x improvement
  - GPU requirement: 2 A100 → 1 A100
  - Latency: 65ms → 25ms

**Breakthrough:** Successfully quantized largest open-source models while maintaining accuracy

</div>

---

## 🔬 Ablation Study: Component Analysis

<div class="compact">

**BERT-large W4/8A8 Ablation (GLUE Average):**

| Component | Group-wise | Token-wise | LKD | Average Score |
|-----------|------------|------------|-----|---------------|
| Baseline PTQ | ❌ | ❌ | ❌ | 35.85 |
| + Group-wise | ✅ | ❌ | ❌ | 66.52 (+30.67) |
| + Token-wise | ✅ | ✅ | ❌ | 81.06 (+14.54) |
| Full ZeroQuant | ✅ | ✅ | ✅ | 81.62 (+0.56) |

**Key Insights:**
- Group-wise quantization: Transforms random predictions to meaningful results
- Token-wise quantization: Major accuracy boost (+14.54 points)
- LKD: Additional refinement for extreme quantization scenarios

</div>

---

## 💡 Data Flexibility: Training-Free Capabilities

<div class="compact">

**GPT-3 350M W4/8A8 Results (Alternative Data Sources):**

| Method | Data Source | Lambada | Average 19 Tasks | WikiText PPL |
|--------|-------------|---------|------------------|--------------|
| ZeroQuant | --- | 10.5 | 33.4 | 92.1 |
| + LKD | Random data | 26.1 | 34.5 | 40.6 |
| + LKD | Wikipedia | 33.9 | 36.2 | 30.4 |
| + LKD | Original data | 37.4 | 36.6 | 31.1 |

**Critical Finding:** LKD works effectively even with alternative datasets, making it practical when original training data is unavailable due to privacy/confidentiality issues

</div>

---

## 🚀 Key Achievements & Impact

<div class="highlight">

**Breakthrough Results:**
- **INT8 Quantization:** Zero-cost deployment with minimal accuracy loss
- **Memory Reduction:** 3x footprint reduction with W4/8A8 + LKD
- **Speed Improvement:** Up to 5.19x speedup on BERT, 5.2x efficiency on GPT-NeoX
- **Scalability:** Successfully applied to models up to 20B parameters

</div>

---
## 🚀 Key Achievements & Impact
<div class="compact">

**Technical Innovations:**
- First comprehensive PTQ solution for billion-scale transformers
- Hardware-friendly quantization schemes with real latency benefits
- Memory-efficient knowledge distillation without original data dependency
- Complete end-to-end system with optimized inference backend

**Practical Impact:**
- Makes large transformer deployment feasible on limited hardware
- Dramatically reduces serving costs while maintaining quality
- Enables real-time inference for large language models

</div>

---

## 🔍 Comparison with Related Work

<div class="compact">

**vs Traditional Quantization Methods:**
- **QAT:** ZeroQuant achieves similar accuracy with 0s vs 2900s training time
- **Standard PTQ:** 6+ point accuracy improvement with no calibration overhead
- **Mixed Precision:** Better results than existing W8A8/16 approaches

**vs Knowledge Distillation:**
- **Memory:** Single layer overhead vs full teacher model
- **Data:** Works with alternative datasets vs requiring original training data
- **Cost:** 0.02-0.027% of pre-training cost vs full retraining

**System Contributions:**
- First to address quantization/dequantization overhead in practice
- Comprehensive solution from algorithm to deployment
- Real hardware acceleration on modern GPU architectures

</div>

---

## 📞 Conclusion & Future Directions

**Contact Information:**
- Paper: "ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers"
- Authors: Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, et al.
- Affiliation: Microsoft
- Code: Available as part of DeepSpeed framework

**Key Takeaways:**
- **Practical Solution:** End-to-end pipeline for large transformer quantization
- **Efficiency:** Dramatic speedup and memory reduction with minimal accuracy loss
- **Scalability:** Proven on models up to 20B parameters
- **Accessibility:** Works without original training data or massive compute resources

**Future Impact:** Enables widespread deployment of large language models in resource-constrained environments, making advanced AI more accessible and cost-effective. 