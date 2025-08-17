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

# 🚀 Why Do Some Inputs Break Low-Bit LLM Quantization?

<div class="author-info">
<strong>Authors:</strong> Ting-Yun Chang, Muru Zhang, Jesse Thomason, Robin Jia<br/>
<strong>Affiliation:</strong> University of Southern California, Los Angeles, CA, USA<br/>
<strong>Venue:</strong> ACL 2025
</div>

---

## 🎯 The Core Question

<div class="highlight">

**Central Mystery:** Why do certain examples suffer from disproportionately large quantization errors across different methods?

</div>

<div class="two-columns">

<div>

**Current Understanding:**
- Low-bit quantization reduces memory
- **Outliers** cause quantization problems
- Methods combat outliers → better performance
- But some examples still break!

</div>

<div>

**Key Research Questions:**
1. **Why** do certain examples have large errors?
2. **What factors** predict quantization errors?
3. **Which parts** of LLMs cause large errors?
4. **Where** do errors arise from?

</div>

</div>

---

## 🔍 Surprising Discovery: Error Correlation

<div class="result-box">

**High Error Correlation Across Methods:**
Average correlation = **0.82** between 50 pairs of quantization methods!

</div>

<div class="compact">

**What This Means:**
- Examples that break one method tend to break **all methods**
- Errors are largely **predetermined** by the full-precision model
- Not just method-specific artifacts
- Suggests fundamental properties of certain inputs

**Implication:** The problem lies deeper than individual quantization techniques!

</div>

---

## 💡 Key Insight: Residual Stream Magnitudes

<div class="highlight">

**Unexpected Finding:** Strong **negative** correlation between quantization errors and residual stream magnitudes!

</div>

<div class="two-columns">

<div>

**Traditional Belief:**
- Large activations → Large errors
- Focus on suppressing outliers
- AWQ shows activation outliers amplify weight errors

</div>

<div>

**Our Discovery:**
- **Smaller** residual magnitudes → **Larger** errors
- Correlation often exceeds **-0.6**
- Reaches **-0.8** in final layers
- Challenges conventional wisdom!

</div>

</div>

**Key Question:** Why does this counterintuitive relationship exist?

---

## 🔄 The RMSNorm Reversal Effect

<div class="highlight">

**The "Reversal Effect":** RMSNorm flips the relative magnitude ordering!

</div>

<div class="compact">

**Mechanism:**
1. **Before RMSNorm:** Examples with large errors have **smaller** residual magnitudes
2. **After RMSNorm:** Same examples have **larger** post-normalization magnitudes
3. **RMSNorm weights (γ)** suppress outliers by assigning smaller values to outlier dimensions
4. **Result:** Examples with fewer outliers get relatively amplified

<div class="equation">
PostLN = RMSNorm(residual) = γ ⊙ (residual / RMS(residual))
</div>

**Impact:** Examples with smaller initial magnitudes → larger normalized magnitudes → amplified quantization errors

</div>

---

## 🧠 Full Mechanistic Explanation

<div class="formula-box">

**Complete Hypothesis:**
1. **Inherent Properties:** Certain examples have smaller residual magnitudes
2. **RMSNorm Reversal:** Smaller residuals → larger post-RMSNorm activations  
3. **Error Amplification:** Large activations amplify quantized weight errors
4. **Layer Accumulation:** Errors accumulate over multiple layers
5. **Final Result:** Large quantization errors in model outputs

</div>

---

## 🧠 Full Mechanistic Explanation

<div class="compact">

**Why Smaller Residual Magnitudes?**
- Examples with large errors have **fewer outliers** in residual states
- Measured by **Kurtosis values** (outlier severity metric)
- Outliers dominate residual magnitudes
- Fewer outliers → smaller overall magnitudes

</div>

---

## 📊 Experimental Validation

<div class="two-columns">

<div>

**Models Studied:**
- **Qwen2.5-7B, Llama3-8B**
- **Mistral-12B, Llama3-70B**
- **3-bit and 4-bit** quantization
- **50 method pairs** analyzed

**Datasets:**
- **FineWeb** (10k examples)
- **PopQA** (long-tail analysis)

</div>

<div>

**Key Correlations:**
- **Qwen2.5-7B:** -0.66 (3-bit avg)
- **Llama3-8B:** -0.76 (3-bit avg)
- **Mistral-12B:** -0.78 (3-bit avg)  
- **Llama3-70B:** -0.80 (3-bit avg)

**Pattern:** Stronger correlations in upper layers and larger models

</div>

</div>

---

## 🎯 Where Do Errors Arise? Early Exiting Analysis

<div class="highlight">

**Early Exiting Technique:** Project hidden states to vocabulary space to measure "readiness for decoding"

</div>

<div class="compact">

**Key Findings:**
1. **Large-error examples** rely heavily on **late layers** for accurate predictions
2. **Control examples** achieve good predictions earlier
3. Large-error examples show **sharp NLL decrease** only in final layers
4. Quantization disrupts this late-layer refinement process

**Implication:** Large-error examples require **precise residual states** through to late layers, but quantization noise accumulates and prevents this precision.

</div>

---

## 🔧 Localization: Cross-Model Activation Patching

<div class="result-box">

**Critical Component Identified:** MLP Gate Projections are most important for maintaining perplexity!

</div>

<div class="two-columns">

<div>

**Patching Experiment:**
Replace quantized activations with full-precision ones from specific components:
- **MLP Gates (H_gate)**
- **MLP Up projections (H_up)**  
- **MLP outputs (H_down)**
- **Multi-Head Attention (H_attn)**

</div>

<div>

**Results:**
- **Patching MLP gates:** Substantial perplexity reduction
- **Patching MLP outputs:** Near full recovery
- **Patching MHA:** Marginal effect
- **Patching MLP up:** Ineffective

**Conclusion:** MLP gates control information flow and are critical for performance

</div>

</div>

---

## 🔬 Technical Deep Dive: MLP Gate Analysis

<div class="compact">

**MLP with Gated Linear Units:**

<div class="equation">
H_gate = σ(Gate · h)<br/>
H_up = Up · h<br/>  
H_down = Down · (H_gate ⊙ H_up)
</div>

**Further Analysis:**
1. **Patching gate inputs** performs nearly as well as patching gate outputs
2. **Restoring gate weights** to 16-bit is ineffective
3. **Noisy activations** are the primary problem, not weight precision

**Key Insight:** The problem is accumulated activation noise, not just quantized weights!

</div>

---

## 📈 Surprising Finding: Long-Tail vs. Well-Represented

<div class="highlight">

**Unexpected Result:** Quantization has **milder impact** on long-tail examples!

</div>

<div class="compact">

**Traditional Assumption:**
- Model compression hurts long-tail examples more
- Well-represented examples should be robust

**Our Findings:**
- **Well-represented examples** are not immune to large degradation
- **Long-tail examples** often more robust to quantization
- Challenges assumptions about compression impact

**Datasets:** Both FineWeb and PopQA show this pattern

</div>

---

## 🎯 Key Technical Contributions

<div class="two-columns">

<div>

**Mechanistic Understanding:**
- **RMSNorm reversal effect** explanation
- **Error accumulation** over layers
- **Residual magnitude** as error predictor
- **Activation noise** vs. weight precision

</div>

<div>

**Methodological Insights:**
- **Early exiting** for error localization
- **Cross-model activation patching**
- **Kurtosis analysis** for outlier quantification
- **Layer-wise correlation** analysis

</div>

</div>

---

## 💭 Implications for Future Methods

<div class="highlight">

**Design Principles for Better Quantization:**

</div>

<div class="compact">

**1. Focus on MLP Gate Projections:**
- Most critical component for maintaining performance
- Develop gate-aware quantization strategies

**2. Consider RMSNorm Reversal Effects:**
- Account for magnitude reversal in normalization
- Design scaling factors that consider post-norm magnitudes

**3. Address Activation Noise:**
- Focus on maintaining activation precision, not just weights
- Develop methods to preserve residual stream quality

**4. Layer-wise Error Accumulation:**
- Prevent error accumulation over layers
- Early intervention strategies

</div>

---

## 📊 Visual Evidence Summary

<div class="center">

**Density Plots Show Clear Patterns:**

</div>

<div class="compact">

**Before RMSNorm:**
- Large-error examples: **Smaller** residual magnitudes
- Control examples: **Larger** residual magnitudes

**After RMSNorm:**  
- Large-error examples: **Larger** post-norm magnitudes
- Control examples: **Smaller** post-norm magnitudes

**Validation:** Positive correlation (>0.6) between post-norm magnitudes and layer-wise MSE errors

</div>

---

## 🔮 Future Directions

<div class="two-columns">

<div>

**Method Development:**
- **Gate-aware quantization** techniques
- **Activation-preserving** strategies  
- **Layer-wise error** mitigation
- **RMSNorm-aware** scaling factors

</div>

<div>

**Research Questions:**
- **Theoretical analysis** of error accumulation
- **Architectural modifications** for better quantization
- **Training-time** quantization awareness
- **Hardware-software** co-design

</div>

</div>

---

## 📞 Conclusion

<div class="center">

**We provide the first mechanistic explanation of why certain examples break low-bit quantization across methods**

</div>

**Key Takeaways:**
✅ **Error correlation** across methods reveals fundamental properties  
✅ **RMSNorm reversal effect** explains counterintuitive magnitude relationships  
✅ **MLP gate projections** are most critical for performance preservation  
✅ **Activation noise** matters more than weight precision  
✅ **Long-tail assumptions** need revisiting  

**Impact:** Opens new research directions for quantization-aware design and activation preservation

---

## 🙏 Thank You!

**Questions & Discussion**

**Contact:**
- **Paper:** "Why Do Some Inputs Break Low-Bit LLM Quantization?"
- **Authors:** Ting-Yun Chang, Muru Zhang, Jesse Thomason, Robin Jia
- **Institution:** University of Southern California
- **Emails:** {tingyun, muruzhan, jessetho, robinjia}@usc.edu

**Key Innovation:** First mechanistic understanding of why certain examples consistently break quantization methods 