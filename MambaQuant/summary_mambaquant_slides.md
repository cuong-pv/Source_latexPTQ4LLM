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
      gap: 20px;
    }
    .two-columns > div {
      flex: 1;
    }
    .compact {
      font-size: 0.8em;
      line-height: 1.1;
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

# 🐍 MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation Methods

**🔄 First comprehensive PTQ for Mamba models**

<div class="author-info">
<strong>Authors:</strong> Zukang Xu, Yuxuan Yue, Xing Hu, Zhihang Yuan, Zixu Jiang, Zhixuan Chen, Jiangyong Yu, Chen Xu, Sifan Zhou, Dawei Yang<br/>
<strong>Affiliations:</strong> Houmo AI, Nanjing University, Harbin Institute of Technology (Shenzhen), Southeast University<br/>
<strong>Venue:</strong> ICLR 2025
</div>

---

## 🚨 Why is Mamba Hard to Quantize?

<div class="two-columns">
<div>
<ul>
<li>Significant outliers in gate/output projections & matrix multiplications</li>
<li>Parallel Scan (PScan) amplifies outliers</li>
<li>Heavy-tailed, uneven channel distributions</li>
<li>Hadamard transform (SOTA for LLMs) fails to align variances in Mamba</li>
</ul>
</div>
<div>
<img src="had_situation_bar3d.png" alt="Outlier visualization" style="max-width: 90%; border-radius: 8px;">
<div class="compact center">Outliers in Mamba's hard layers</div>
</div>
</div>

<div class="highlight">
<strong>Key Problem:</strong> Existing quantization methods for Transformers/LLMs do not generalize to Mamba due to unique architectural properties.
</div>

---

## 💡 MambaQuant: Our Solution

<div class="two-columns">
<div>
<strong>Core Idea:</strong> Align channel variances before quantization!
<ul>
<li><strong>KLT-Enhanced Rotation (Offline):</strong> Adapts rotation matrix to channel statistics using Karhunen-Loève Transform</li>
<li><strong>Smooth-Fused Rotation (Online):</strong> Equalizes channel variances, merges smoothing into weights</li>
</ul>
</div>
<div>
<img src="max_var_compare.png" alt="Variance alignment" style="max-width: 90%; border-radius: 8px;">
<div class="compact center">Variance before/after MambaQuant</div>
</div>
</div>

---

## 🧮 Why Hadamard Alone Fails

Given centered data matrix $\mathbf{X}$ and Hadamard matrix $\mathbf{H}$:
$$
\mathbf{C}_{XH} = \frac{1}{n-1} \mathbf{H}^T \mathbf{K} \mathbf{\Lambda} \mathbf{K}^T \mathbf{H}
$$
where $\mathbf{K}$, $\mathbf{\Lambda}$ are eigenvectors/values of $\mathbf{X}^T\mathbf{X}$.

- Hadamard is fixed, but $\mathbf{K}$, $\mathbf{\Lambda}$ are data-dependent
- Channel variances remain inconsistent after Hadamard
- Leads to suboptimal quantization

<div class="result-box">
<strong>Insight:</strong> Need a data-adaptive rotation to truly align variances!
</div>

---

## 🌀 KLT-Enhanced Rotation (Offline)

<div class="two-columns">
<div>

Compute covariance of calibration data

Eigen-decompose: $\mathbf{C}_X = \mathbf{K}\mathbf{\Lambda}\mathbf{K}^T$

Form rotation: $\mathbf{H}_K = \mathbf{K}\mathbf{H}$

Apply to weights/activations before quantization

</div>
<div>
<img src="offline_rotate.png" alt="KLT-Enhanced Rotation" style="max-width: 90%; border-radius: 8px;">
<div class="compact center">Offline KLT-Enhanced rotation</div>
</div>
</div>

After KLT-Enhanced rotation, all channel variances become equal:
$$
(\mathbf{C}_{XH_K})_{ll} = \frac{1}{(n-1)m} \sum_{j=1}^m \lambda_j
$$
---

## 🔧 Smooth-Fused Rotation (Online)

<div class="two-columns">
<div>
<ul>
<li>Apply smoothing vector before Hadamard rotation</li>
<li>Smoothing factors absorbed into weights (no extra inference cost)</li>
<li>Special S-SiLU activation for output projection</li>
<li>Custom fusion for matrix multiplication and PScan</li>
</ul>
</div>
<div>
<img src="smooth_designs.png" alt="Smooth-Fused Rotation" style="max-width: 90%; border-radius: 8px;">
<div class="compact center">Smooth-fused design in Mamba block</div>
</div>
</div>

S-SiLU: $\text{S-SiLU}(\mathbf{x}, s) = \mathbf{x} \odot \sigma(s \odot \mathbf{x})$


---

## 🏆 Results: MambaQuant in Action

<div class="two-columns">
<div>
<ul>
<li>8-bit quantization: <strong>&lt;1% accuracy loss</strong> for both weights and activations</li>
<li>4-bit weights: ~1% accuracy drop (vision tasks)</li>
<li>Outperforms Hadamard/QuaRot on Vim, Mamba-ND, Mamba-LLM</li>
<li>First comprehensive PTQ for Mamba family</li>
</ul>
</div>
<div>
<img src="pscan_compare.png" alt="Performance comparison" style="max-width: 90%; border-radius: 8px;">
<div class="compact center">Performance on vision/language tasks</div>
</div>
</div>

<div class="result-box">
<strong>Key Achievement:</strong> MambaQuant enables efficient, accurate quantization for all Mamba models!
</div>

---

## 🚀 Takeaways & Impact

<div class="two-columns">
<div>
<strong>Contributions:</strong>
<ul>
<li>Diagnosed unique quantization challenges in Mamba</li>
<li>Proposed KLT-Enhanced and Smooth-Fused rotations</li>
<li>Unified framework for both vision and language Mamba models</li>
<li>Open-sourced for the community</li>
</ul>
</div>
<div>
<strong>Impact:</strong>
<ul>
<li>First to achieve &lt;1% loss for 8-bit quantization in Mamba</li>
<li>Enables practical deployment of Mamba in resource-constrained settings</li>
<li>Foundation for future research in SSM quantization</li>
</ul>
</div>
</div>

<div class="highlight">
MambaQuant: Setting the standard for post-training quantization in the Mamba era!
</div>

--- 