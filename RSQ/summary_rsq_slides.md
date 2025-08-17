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

# 🚀 RSQ: Learning from Important Tokens Leads to Better Quantized LLMs

**🔄 Rotate, Scale, then Quantize**

<div class="author-info">
<strong>Authors:</strong> Yi-Lin Sung, Prateek Yadav, Jialu Li, Jaehong Yoon, Mohit Bansal<br/>
<strong>Affiliation:</strong> Department of Computer Science, UNC at Chapel Hill<br/>
<strong>Venue:</strong> ICML 2025
</div>

---

## 🎯 The Core Problem

<div class="two-columns">

<div>

**Traditional Layer-wise Quantization:**
- Treats all tokens **equally**
- Minimizes reconstruction loss uniformly
- Ignores token importance variations
- Suboptimal for limited capacity models

</div>

<div>

**Key Insight:**
> LLMs don't treat all tokens equally!
- Initial tokens get strong attention
- Some tokens contribute most attention values
- Not all tokens are equal in training

</div>

</div>

---

## 💡 Surprising Discovery

<div class="result-box">

**Using FEWER tokens can improve performance!**

</div>

<div class="compact">

**Experiment Setup:**
- Divide 4096 tokens into 4 chunks (1024 each)
- Apply reconstruction loss to only one chunk at a time
- Compare performance across chunks

**Results on LLaMA3-8B-Instruct:**
- **1st chunk only:** 9.27 PPL, 64.5% accuracy
- **All tokens:** 9.51 PPL, 63.8% accuracy  
- **Other chunks:** 10.16-10.26 PPL, 61.3-61.7% accuracy

</div>

---

## 🔄 RSQ: Three-Step Framework

<div class="center">

![RSQ Main Figure](figures/RSQ_main.pdf)


<!-- <div class="center">
  <img src="figures/RSQ_main.pdf" alt="RSQ Main Figure" style="max-width: 90%; border-radius: 12px; box-shadow: 0 4px 16px rgba(25, 118, 210, 0.10); margin: 20px 0;">
</div> -->





</div>

**1. 🔄 Rotate:** Apply orthogonal transformations to mitigate outliers  
**2. ⚖️ Scale:** Reweight tokens based on importance  
**3. 📊 Quantize:** Use GPTQ with scaled tokens

---

## 🔄 Step 1: Rotate

<div class="two-columns">

<div>

**Purpose:**
- Mitigate weight outliers
- Enable computational invariance
- Improve quantization quality

**Implementation:**
- Convert LayerNorm to RMSNorm
- Apply randomized Hadamard matrix
- Maintain model functionality

</div>

<div>

**Challenge:** 
LLaMA-like models use LayerNorm (not RMSNorm)

**Solution:**
Following SliceGPT approach:
- Fuse LayerNorm's linear component
- Apply rotation matrix **Q**
- Preserve computational equivalence

</div>

</div>

---

## ⚖️ Step 2: Scale

**Traditional objective:** 
<div class="equation">
||WX - W̃X||²₂ = Σᵢ ||Wxᵢ - W̃xᵢ||²₂
</div>

**RSQ objective:**
<div class="equation">
||(WX - W̃X)R||²₂ = Σᵢ ||rᵢ(Wxᵢ - W̃xᵢ)||²₂
</div>

Where **R** is a diagonal matrix with entries (r₁, r₂, ..., rₜ) representing token importance weights.

---

## 📊 Step 3: Quantize

**Modified GPTQ Framework:**

<div class="equation">
H<sub>RSQ</sub> = 2XR²X<sup>T</sup>
</div>

- **H<sub>RSQ</sub>:** Modified Hessian matrix
- **XR:** Scaled token features
- Same optimization procedure as GPTQ
- Preserves efficiency and compatibility

---

## 🎯 Token Importance Strategies

<div class="two-columns">

<div>

**Heuristic Approaches:**
- **First-N:** Use first N tokens only
- **First&Last-N:** Use first N/2 and last N/2 tokens
- Simple but effective baseline

</div>

<div>

**Dynamic Approaches:**
1. **TokenFreq:** Based on token frequency
2. **ActNorm:** Based on activation norms  
3. **ActDiff:** Based on feature changes
4. **TokenSim:** Based on token similarity
5. **AttnCon:** Based on attention scores ⭐

</div>

</div>

---

## 🎯 Attention Concentration (AttnCon)

**Best performing strategy!**

<div class="equation">
R = {Σ<sub>m,i</sub> A<sub>mij</sub> : 1 ≤ j ≤ T}
</div>

**Key Properties:**
- Leverages multi-head attention maps
- Identifies "heavy hitter" tokens
- Captures token impact on others
- Naturally handles causal attention

**Observation:** AttnCon consistently assigns higher importance to initial and final tokens

---

## 📈 Dataset Expansion

<div class="two-columns">

<div>

**Problem:**
- Important tokens biased toward specific positions
- Other positions overlooked
- Inefficient token utilization

</div>

<div>

**Solution:**
- Generate shifted versions of sequences
- Offset by T/M, 2T/M, ..., (M-1)T/M
- Ensure every token can occupy important positions
- **M = 8** expansion factor

</div>

</div>

**Benefits:** More even token importance distribution, improved performance across all strategies

---

## 🏆 Main Results

<div class="highlight">

**RSQ vs. Baselines (3-bit quantization)**
- **LLaMA3-8B:** +1.6% average accuracy improvement
- **Mistral-NeMo-12B:** +0.9% average accuracy improvement  
- **Qwen2.5-7B:** +0.4% average accuracy improvement

</div>

<div class="compact">

**Evaluation Tasks:**
WikiText-2, LAMBADA, WinoGrande, ARC, HellaSwag, PIQA, MMLU, GSM8k, TruthfulQA

**Key Findings:**
- Consistent improvements across model families
- Significant perplexity reductions
- Strong performance on diverse tasks

</div>

---

## 🔬 Ablation Studies

<div class="two-columns">

<div>

**Optimal Token Count:**
- Performance peaks at ~512-256 tokens
- Too few tokens hurt performance
- Sweet spot: 5-10% of total tokens

**Strategy Comparison:**
- AttnCon: **9.028** PPL (best)
- ActNorm: 9.075 PPL
- TokenSim: 9.047 PPL
- TokenFreq/ActDiff: Less competitive

</div>

<div>

**Key Insights:**
- First&Last-N > First-N
- Lower emphasis on less important tokens beneficial
- Data expansion helps all strategies
- Attention-based weighting most effective

</div>

</div>

---

## 📏 Long-Context Evaluation

<div class="result-box">

**RSQ maintains strong long-context performance!**

</div>
<div class="compact">

**Benchmarks Tested:**
- **LongEval:** +3.0% improvement over QuaRot
- **L-Eval:** +2.5% improvement
- **LongICLBench:** +0.6% improvement  
- **LongCodeArena:** +0.025 improvement

**Key Findings:**
- Focusing on subset of tokens captures long-term dependencies
- Quantized models sometimes outperform 16-bit models
- Calibration dataset length matching insufficient

</div>

---

## 🔧 Generalizability Study

<div class="two-columns">

<div>

**Model Sizes:**
- Mistral: 7B, 12B, 22B
- Consistent improvements across scales
- Larger gap for bigger models

**Calibration Datasets:**
- WikiText-2, RedPajama, C4, PTB
- Robust across different data sources

</div>

<div>

**Bit Precisions:**
- 2-bit, 3-bit, 4-bit quantization
- **Larger improvements at lower bits**
- Critical for extreme compression

**Vector Quantization:**
- Compatible with E8P codebooks
- Works with LDLQ framework
- Maintains performance gains

</div>

</div>

---

## 🎯 Key Technical Innovations

<div class="two-columns">

<div>

**Methodological:**
- Token importance weighting in layer-wise quantization
- Seamless GPTQ integration
- Attention-based importance scoring
- Dataset expansion technique

</div>

<div>

**Practical:**
- No additional runtime cost
- Compatible with existing frameworks
- Generalizable across model families
- Effective for extreme compression

</div>

</div>

---

## 📊 Performance Highlights

<div class="result-box center">

**🎯 1.6% average accuracy improvement on LLaMA3**  
**📉 9.51 → 9.27 WikiText-2 perplexity**  
**🔢 Consistent gains across 2/3/4-bit quantization**  
**📏 Superior long-context task performance**

</div>

<div class="compact">

**Impact:**
- First comprehensive token importance framework for LLM quantization
- Challenges uniform token treatment assumption
- Enables better extreme compression
- Maintains efficiency and compatibility

</div>

---

## 🔮 Future Directions & Limitations

<div class="two-columns">

<div>

**Future Work:**
- Advanced calibration dataset strategies
- Better long-context optimization
- Integration with other compression techniques
- Theoretical analysis of token importance

</div>

<div>

**Current Limitations:**
- Heuristic nature of some approaches
- Positional biases in importance scores
- Limited theoretical understanding
- Dataset expansion overhead

</div>

</div>

---

## 📞 Conclusion

<div class="center">

**RSQ demonstrates that learning from important tokens is crucial for effective LLM quantization**

</div>

**Key Takeaways:**
✅ Not all tokens are equal in quantization  
✅ Attention-based weighting most effective  
✅ Consistent improvements across models and tasks  
✅ Critical for extreme compression scenarios  
✅ Maintains long-context capabilities  

**Code Available:** https://github.com/ylsung/rsq

---

## 🙏 Thank You!

**Questions & Discussion**

**Contact:**
- **Paper:** "RSQ: Learning from Important Tokens Leads to Better Quantized LLMs"
- **Authors:** Yi-Lin Sung, Prateek Yadav, Jialu Li, Jaehong Yoon, Mohit Bansal
- **Email:** ylsung@cs.unc.edu
- **Institution:** UNC Chapel Hill
- **Code:** https://github.com/ylsung/rsq 