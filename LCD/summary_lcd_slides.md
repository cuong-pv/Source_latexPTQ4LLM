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
      padding: 15px;
      border-radius: 8px;
      margin: 15px 0;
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
      font-size: 0.85em;
      line-height: 1.3;
    }
    .center {
      text-align: center;
    }
    .equation {
      background: #f0f9ff;
      padding: 15px;
      border-radius: 8px;
      border-left: 4px solid #3b82f6;
      font-family: 'Times New Roman', serif;
      margin: 15px 0;
    }
    .result-box {
      background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%);
      border: 2px solid #4caf50;
      padding: 20px;
      border-radius: 8px;
      margin: 15px 0;
      font-weight: bold;
    }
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

# 📱 LCD: Advancing Extreme Low-Bit Clustering for Large Language Models via Knowledge Distillation

**🔗 Learning, Clustering, and Distillation**

<div class="author-info">
<strong>Authors:</strong> Fangxin Liu, Ning Yang, Junping Zhao, Tao Yang, Haibing Guan, Li Jiang<br/>
<strong>Affiliations:</strong> Shanghai Jiao Tong University, Shanghai Qi Zhi Institute, Alibaba Group, Huawei Technologies<br/>
<strong>Venue:</strong> ACL 2025
</div>

---

## 🎯 The Challenge: Extreme Low-Bit Quantization

<div class="two-columns">

<div>

**Current State:**
- 8-bit and 4-bit quantization successful
- **Below 4-bit:** Significant performance degradation
- Huge memory and computational requirements
- Deployment challenges on resource-constrained devices

</div>

<div>

**Key Problems:**
1. **Accuracy under extreme low-bit clustering**
   - Conventional methods like k-means lack optimization
   - Clustering errors grow with model size

2. **Efficient inference with clustered weights**
   - Centroids stored as high-bit floating-point
   - Outliers in activations make compression hard

</div>

</div>

---

## 💡 Why Clustering > Quantization?

<div class="center">

<img src="figure/cluster_profiling.pdf" alt="Clustering vs Quantization" style="max-width: 85%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;">

</div>

<div class="result-box">

**Clustering achieves significantly lower Mean Squared Error (MSE) than conventional quantization**

</div>

- **Flexible centroid optimization** vs. fixed bit-width constraints
- **Adaptive control** over number of clusters
- **Better approximation** of original data distribution

---

## 🔄 LCD Method Comparison

<div class="center">

<img src="figure/method-compare.pdf" alt="Method Comparison" style="max-width: 90%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;">

</div>

<div class="compact">

**Three Paradigms:**
- **(a) Pruning-based:** Identify and prune unimportant weights
- **(b) Quantization-based:** Update weights and reduce bit width  
- **(c) Cluster-based (Ours):** Fine-tune centroid values and counts, enabling LUT instead of multiplication

</div>

---

## 🏗️ LCD Framework Overview

<div class="center">

<img src="figure/alg-framework.pdf" alt="LCD Framework" style="max-width: 90%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;">

</div>

**Self-Distillation Strategy:**
- Full-precision model acts as **teacher**
- Clustered model serves as **student**
- Combines clustering with knowledge distillation

---

## 🎲 DBCI: Density-Based Centroid Initialization

<div class="two-columns">

<div>

**Traditional K-means Problems:**
- Requires predefined cluster number K
- Poor centroid initialization with extreme low-bit
- Heavy computational resources
- Values shifted due to parameter distribution

</div>

<div>

**DBCI Solution:**
1. **Sort weights** by value
2. **Identify σ** from 68.27%, 95.44%, 99.74% percentiles
3. **Initialize core points** at extremes
4. **Calculate MinPts** and eps = σ/MinPts
5. **Apply DBSCAN** to remaining points
6. **Compute centroids** minimizing L1-norm

</div>

</div>

<div class="result-box">

**DBCI reduces initial centroids to 15-20, significantly shortening training time**

</div>

---

## ⚖️ Hessian-Guided Optimization

<div class="formula-box">

**Optimization Objective:**
```
Δ W^t = η × (∇L / diag(H^t))
```

**Progressive & Speculative Methods:**
- Progressive: Merge centroids when Trace(H^t) < θ
- Speculative: Try new clustering, rollback if loss > Θ

</div>

<div class="two-columns">

<div>

**Progressive Optimization:**
- Monitor Hessian trace as stability indicator
- Merge closest centroids when stable
- Gradual centroid reduction

</div>

<div>

**Speculative Optimization:**
- Attempt aggressive centroid reduction
- Maintain backup of previous state
- Rollback if performance degrades

</div>

</div>

---

## 🌊 Activation Smoothing Strategy

<div class="highlight">

**Challenge:** Activation outliers prevent low-bit quantization

**Solution:** Layer-wise smoothing transformation

</div>

<div class="equation">

**Smoothing Formula:**
```
X_smooth = X / s_m
W_smooth = W × s_m
```

Where s_m is computed from weight statistics per layer

</div>

<div class="compact">

**Benefits:**
- Reduces activation dynamic range
- Enables joint weight-activation compression
- Maintains mathematical equivalence
- Prepares for efficient LUT-based inference

</div>

---

## 🔍 Table Lookup Inference System

<div class="center">

<img src="figure/alg-LUT_infer.pdf" alt="LUT Inference" style="max-width: 80%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;">

</div>

**Three-Stage Pipeline:**
1. **Input Transformation:** Smooth + quantize to low-bit indices
2. **Bucket Table Lookup:** Retrieve precomputed values
3. **Accumulation:** Sum results for final output

---

## 🚀 Inference Optimizations

<div class="two-columns">

<div>

**Centroid-Stationary Bucket LUT:**
- Partition large table into smaller buckets
- Based on weight centroids
- Enable parallel lookups
- Reduce memory overhead

</div>

<div>

**Key Optimizations:**
- **Symmetric quantization:** Store only non-negative indices
- **<16 centroids:** Enable 4-bit representation
- **No dequantization:** Direct accumulation
- **Hardware-friendly:** Compatible with T-MAC, LUT Tensor Cores

</div>

</div>

<div class="result-box">

**Replaces complex floating-point multiplications with efficient table lookups**

</div>

---

## 📊 Experimental Results: Clustering Performance

<div class="center">

| Model | Dataset | Baseline | LCD Performance | Centroids |
|-------|---------|----------|-----------------|-----------|
| **BERT-large** | SST-2 (Acc%) | 92.9 | **92.7** | **5** |
| **GPT2-XL** | WikiText-2 (PPL) | 18.34 | **18.78** | **6** |
| **LLaMA-2-7B** | WikiText-2 (PPL) | 5.47 | **5.77** | **8** |

</div>

<div class="result-box">

**Achieves 2-3 bit equivalent compression with minimal accuracy loss**

</div>

---

## 🏆 Comparison with State-of-the-Art

<div class="compact">

| Method | Bits | WikiText-2↓ | C4↓ | PIQA↑ | HellaSwag↑ | WinoGrande↑ | ARC-c↑ |
|--------|------|-------------|-----|-------|------------|-------------|--------|
| **FP16** | 16 | 5.47 | 6.97 | 78.4 | 57.1 | 68.4 | 43.3 |
| QServe | 4 | 6.76 | - | 78.1 | 56.0 | 68.6 | 44.8 |
| GPTQ | 3 | 6.38 | - | 75.5 | 51.7 | 67.2 | 38.4 |
| LLM-QAT | 3 | 6.02 | - | 77.3 | 54.7 | 68.4 | 40.6 |
| QuIP# | 3 | 5.79 | 7.32 | 77.3 | - | 66.5 | 39.2 |
| BitDistiller | 3 | 5.97 | - | 77.0 | 55.4 | 68.4 | 41.2 |
| SKIM | 3.2* | 6.07 | 7.52 | - | - | - | - |
| **LCD (Ours)** | **3.3* (10)** | **5.58** | **7.25** | **78.1** | **56.5** | 68.3 | 42.0 |
| **LCD (Ours)** | **3* (8)** | **5.77** | **7.42** | 77.3 | 55.8 | 68.1 | 41.6 |

</div>

---

## ⚡ Inference Speedup Results

<div class="center">

<img src="figure/speedup.pdf" alt="Speedup Results" style="max-width: 85%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;">

</div>

<div class="result-box">

**Up to 6.2× end-to-end inference speedup compared to FP16 baseline**

</div>

<div class="compact">

- **2.3 bits (5 centroids):** ~4× speedup
- **2.6 bits (6 centroids):** ~5× speedup  
- **3 bits (8 centroids):** ~6× speedup
- Consistent across different model architectures

</div>

---

## 🔬 Ablation Studies

<div class="two-columns">

<div>

**DBCI vs K-means:**
- DBCI provides better initialization
- Faster convergence
- More stable clustering results
- Automatic parameter selection

</div>

<div>

**Progressive vs Speculative:**
- Progressive: Conservative, stable
- Speculative: Aggressive, faster
- Combined: Best of both worlds
- Adaptive centroid reduction

</div>

</div>

<div class="highlight">

**Smoothing Impact:**
- Enables activation compression
- Critical for LUT efficiency
- Maintains model accuracy
- Hardware-friendly implementation

</div>

---

## 🎯 Key Contributions Summary

<div class="highlight">

**1. Novel Framework:** LCD combines clustering with knowledge distillation for extreme low-bit compression

**2. DBCI Algorithm:** Density-based centroid initialization without prior knowledge requirements

**3. Dual Optimization:** Progressive and speculative strategies for efficient centroid reduction

**4. LUT Inference:** Table lookup system replacing multiplications with efficient memory access

</div>

<div class="result-box">

**Achieves SOTA accuracy at ultra-low bit-widths (2-3 bits) with significant speedup**

</div>

---

## 🔮 Future Directions & Impact

<div class="two-columns">

<div>

**Potential Extensions:**
- Multi-modal models (vision + language)
- Dynamic clustering during inference
- Hardware-specific optimizations
- Integration with other compression techniques

</div>

<div>

**Real-World Impact:**
- Edge device deployment
- Mobile AI applications
- Energy-efficient inference
- Cost-effective model serving

</div>

</div>

<div class="highlight">

**LCD makes extreme quantization practical for real-world LLM deployment**

</div>

---

## 🙏 Thank You!

<div class="center">

**Questions & Discussion**

</div>

<div class="author-info">

**Paper:** LCD: Advancing Extreme Low-Bit Clustering for Large Language Models via Knowledge Distillation

**Key Innovation:** Self-distillation framework achieving 2-3 bit compression with 6.2× speedup

**Contact:** Shanghai Jiao Tong University & Shanghai Qi Zhi Institute

</div>

<div class="result-box">

**Remember:** Clustering + Distillation = Extreme Efficiency! 🚀

</div> 