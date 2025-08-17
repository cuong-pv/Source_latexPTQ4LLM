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

# SensiBoost: Towards Superior Quantization Accuracy
## A Layer-sensitive Approach

### Feng Zhang, Yanbin Liu, Weihua Li, Jie Lv, Xiaodan Wang, Quan Bai
### Auckland University of Technology | Yanbian University | University of Tasmania

---

# The Quantization Challenge in LLMs

## **Current Limitations of Uniform Quantization**

<div class="two-columns">
<div>

### **Existing Methods:**
- ❌ **Uniform configurations**: Same quantization for all layers
- ❌ **Ignores layer differences**: Varying quantization difficulty
- ❌ **Suboptimal performance**: Fails to account for layer sensitivity
- ❌ **Fixed trade-offs**: Memory vs accuracy not optimized per-layer

</div>
<div>

### **The Problem:**
- 🎯 **Different layers have different sensitivities** to quantization
- 📊 **Some layers need more precision** than others
- 💾 **Memory budget allocation** should be adaptive
- 🔍 **Need to identify challenging layers** systematically

</div>
</div>

<div class="highlight">

**Key Insight**: Layers in LLMs have varying quantization difficulties - uniform allocation is suboptimal

</div>

---

# SensiBoost Solution Overview

## **Layer-Sensitive Quantization Framework**

<div class="two-columns">
<div>

### **SensiBoost Approach:**
- 🎯 **Activation sensitivity**: Measures layer response to quantization
- 📊 **Adaptive allocation**: More memory to sensitive layers
- 🔍 **Outlier detection**: Identifies layers needing extra budget
- ⚡ **Minimal overhead**: Only 2% memory increase

### **KurtBoost Approach:**
- 📈 **Weight distribution analysis**: Uses Kurtosis metrics
- 🎯 **Outlier identification**: Detects layers with extreme distributions
- 🔧 **Architecture agnostic**: No calibration data needed
- 💾 **Efficient computation**: Lightweight metric calculation

</div>
<div>

### **Core Innovation:**
- **Layer-wise sensitivity features** guide memory allocation
- **Outlier detection algorithm** identifies challenging layers
- **Mixed-precision strategy** with targeted budget boost
- **Superior accuracy** with minimal memory overhead

### **Key Benefits:**
- ✅ **Up to 9% perplexity reduction**
- ✅ **Only 2% memory increase**
- ✅ **Compatible with existing methods**
- ✅ **Robust across model families**

</div>
</div>

---

# Activation Sensitivity Analysis

## **Measuring Layer-wise Quantization Sensitivity**

### **Sensitivity Score Calculation:**

<div class="formula">

**Mean Squared Error between Full-precision and Quantized Outputs:**
$$\text{Sensitivity}_i = \text{MSE}(\text{Output}^{\text{FP}}_i, \text{Output}^{\text{Quant}}_i)$$

**Where:**
- Layer $i$ processes calibration data through both FP and quantized weights
- MSE computed across multiple calibration datasets
- Robust across WikiText-2, C4, PileEval, and synthetic BoS dataset

</div>

### **Key Properties of Sensitivity:**
1. **Dataset Independence**: Consistent patterns across different datasets
2. **Quantization Method Independence**: Robust to underlying quantization approach  
3. **Bit Budget Consistency**: Patterns maintained across different bit budgets
4. **Fine-tuning Preservation**: Base model sensitivity preserved in fine-tuned variants

---

# Kurtosis-Based Layer Analysis


### **Kurtosis Formulation:**

<div class="formula">

**Standardized Fourth Moment:**
$$k = \frac{\sum_{i=1}^{n}(w_i-\bar{W})^4/n}{(\sum_{i=1}^{n}(w_i-\bar{W})^2/n)^2}$$

**Where:**
- $w_i$: Individual weight values
- $\bar{W}$: Mean of all weights in the layer
- $n$: Total number of weights

</div>

### **Kurtosis Types & Implications:**
- **Mesokurtic (k = 3)**: Normal distribution, standard quantization difficulty
- **Leptokurtic (k > 3)**: Narrow peak, sharp distribution → **Easier to quantize**
- **Platykurtic (k < 3)**: Wide peak, flat distribution → **Harder to quantize**

<div class="highlight">

**Key Insight**: Higher Kurtosis indicates presence of outliers, making quantization more challenging

</div>

---

# Outlier Detection Algorithm

## **Identifying Sensitive Layers for Extra Budget Allocation**

### **Mathematical Framework:**

<div class="formula">

**Sensitivity Dataset:**
$$S = \{s_1, s_2, \ldots, s_n\}$$

**Difference Set (Rate of Change):**
$$D = \{s_2-s_1, s_3-s_2, \ldots, s_n-s_{n-1}\}$$

**Alternative Ratio Set (for ascending patterns):**
$$D = \left\{\frac{s_2}{s_1}, \frac{s_3}{s_2}, \ldots, \frac{s_n}{s_{n-1}}\right\}$$

</div>

### **Z-Score Based Outlier Detection:**

<div class="formula">

$$D' = \left\{d \in D \mid \frac{|d - \mu|}{\sigma} > 3 \right\}$$

$$Top_m(D') = \{d \in D' \mid \text{Rank}(d, D') \leq m\}$$

</div>

---

# SensiBoost & KurtBoost Implementation

## **Algorithm Framework & Boost Stop Mechanism**

### **Core Algorithm Steps:**
1. **Load pre-calculated metrics**: Sensitivity scores or Kurtosis values
2. **Apply outlier detection**: Identify top-m sensitive layers  
3. **Allocate adaptive budget**: Normal budget + boost stops for sensitive layers
4. **Execute quantization**: Apply underlying method with adaptive allocation

### **Boost Stop Configuration:**

<div class="formula">

**Budget Allocation Formula:**
$$\text{Budget}_{\text{sensitive}} = \text{Budget}_{\text{base}} + \text{Boost Steps} \times \Delta$$

**Where:**
- Base budget: Standard quantization bit allocation
- Boost steps: Additional memory allocation (1-12 stops available)
- $\Delta$: Incremental budget per boost step

</div>

---

### **Top-m Layer Selection:**
- **m = 0**: All detected outliers get extra budget
- **m > 0**: Only top-m ranked layers by sensitivity/Kurtosis
- **Flexible control**: Balance between performance and memory usage

---

# Experimental Setup & Methodology

## **Comprehensive Evaluation Framework**

<div class="two-columns">
<div>

### **Models Tested:**
- **LLaMA-2-7B**: Base model evaluation
- **LLaMA-2-13B**: Larger model scaling
- **LLaMA-3-8B**: Latest architecture validation

### **Datasets Used:**
- **WikiText-2**: Standard language modeling benchmark
- **C4**: Large-scale web text evaluation  
- **PileEval**: Diverse text domains
- **Branch of Science (BoS)**: Synthetic scientific text

</div>
<div>

### **Configuration Matrix:**
- **Boost stops**: 2 and 3 settings
- **Top-m values**: 1, 2, 3, and 0 (all outliers)
- **Base bit budgets**: 6 different configurations
- **Total test cases**: 576 comprehensive evaluations

### **Ablation Studies:**
- **Random layer selection**: Avoiding SensiBoost/KurtBoost layers
- **Same memory allocation**: Fair comparison with random choice
- **Win-tie-loss scoring**: Quantitative performance analysis

</div>
</div>

---

# Experimental Results: Performance Improvements

## **Perplexity Reduction with Minimal Memory Overhead**

<div class="compact">

### **Key Performance Metrics:**

| Method | Model | Base PPL | Improved PPL | Memory Increase | Improvement |
|--------|-------|----------|--------------|-----------------|-------------|
| **SensiBoost** | LLaMA-3-8B | Baseline | **9% reduction** | **+2%** | Significant |
| **KurtBoost** | LLaMA-2-7B | Baseline | **7% reduction** | **+2%** | Strong |
| **SensiBoost** | LLaMA-2-13B | Baseline | **6% reduction** | **+2%** | Notable |

</div>

### **Win-Tie-Loss Analysis:**
- **SensiBoost vs Ablation**: Consistently outperforms random selection
- **KurtBoost vs Ablation**: Superior performance across all model sizes
- **Both methods vs HQQ baseline**: Significant improvements in most configurations
- **Memory efficiency**: Best performance achieved with ~2% budget increase

<div class="highlight">

**Result**: Both methods demonstrate clear advantages over uniform quantization and random layer selection

</div>

---

# Method Comparison: SensiBoost vs KurtBoost



<div class="two-columns">
<div>

### **SensiBoost Advantages:**
- 🎯 **Precision targeting**: Direct measurement of quantization impact
- 📊 **Optimal for smaller models**: Best performance on LLaMA-2 7B/13B
- 🔍 **Fine-grained analysis**: Layer-by-layer sensitivity measurement
- ⚡ **Maximum performance**: Achieves lowest perplexity in many cases

### **SensiBoost Limitations:**
- 💻 **Computational overhead**: Requires calibration data and forward passes
- 🏗️ **Architecture dependent**: Tied to specific model structures
- 📈 **Scaling challenges**: Less effective on larger models (13B+)

</div>
<div>

### **KurtBoost Advantages:**
- ⚡ **Efficiency**: Lightweight computation, no calibration needed
- 🏗️ **Architecture agnostic**: Works across different model types
- 📊 **Consistent performance**: Stable across all model sizes
- 🎯 **Fine-grained control**: Per-module Kurtosis analysis

### **KurtBoost Limitations:**
- 📉 **Indirect measurement**: Kurtosis proxy for quantization difficulty
- 🎯 **Less targeted**: May not capture all sensitivity nuances
- 📊 **Moderate gains**: Generally slightly lower improvements than SensiBoost

</div>
</div>

### **Recommendation**: KurtBoost for general use, SensiBoost for maximum performance on smaller models

---

# Technical Implementation Details

## **Integration with Existing Quantization Methods**

### **Compatibility Framework:**

<div class="formula">

**Generic Integration:**
$$\text{Quantize}(\text{Layer}_i) = \begin{cases} 
\text{BaseMethod}(\text{Layer}_i, \text{Budget}_{\text{base}}) & \text{if } i \notin \text{Sensitive} \\
\text{BaseMethod}(\text{Layer}_i, \text{Budget}_{\text{base}} + \text{Boost}) & \text{if } i \in \text{Sensitive}
\end{cases}$$

</div>

<div class="two-columns">
<div>

### **HQQ Integration Example:**
- **Base configurations**: 12 available bit budget stops
- **Boost mechanism**: Additional stops for sensitive layers
- **Memory calculation**: Precise budget tracking per layer
- **Fallback handling**: Maximum budget constraints respected

</div>
<div>


### **Practical Deployment:**
- **Pre-computed metrics**: Sensitivity/Kurtosis can be calculated offline
- **Minimal runtime overhead**: Fast layer identification
- **Modular design**: Easy integration with GPTQ, AWQ, BnB
- **Production ready**: Tested on real model families

---

# Ablation Studies & Validation

## **Confirming Method Effectiveness**

### **Ablation Test Design:**

<div class="formula">

**Layer Selection for Ablation:**
$$J_s = \{h_1, h_2, \ldots, h_p \mid h_i \in \hat{I}, h_i \neq h_j \, \forall i \neq j, p = |I'_s|\}$$

$$\hat{I} = I \setminus (I'_s \cup I'_k)$$

**Where:**
- $I'_s$: Layers identified by SensiBoost
- $I'_k$: Layers identified by KurtBoost  
- $\hat{I}$: Remaining layers (ablation candidate pool)
- $J_s, J_k$: Random layer selections for ablation tests

</div>

---

### **Validation Results:**
- **Systematic outperformance**: Both methods beat random selection
- **Statistical significance**: Clear win-tie-loss advantages
- **Cross-model validation**: Consistent across LLaMA family
- **Method robustness**: Performance maintained across different bit budgets

---

# Key Properties & Robustness Analysis

## **Sensitivity & Kurtosis Characteristics**

<div class="two-columns">
<div>

### **Sensitivity Properties:**
1. **Dataset Independence**: 
   - Consistent patterns across WikiText-2, C4, PileEval
   - Robust to domain-specific content
   
2. **Method Independence**:
   - Same sensitivity patterns for HQQ, GPTQ, AWQ
   - Universal applicability

3. **Bit Budget Consistency**:
   - Relative patterns preserved across 3-bit to 8-bit
   - Magnitude scaling but pattern preservation

</div>
<div>

4. **Fine-tuning Preservation**:
   - Base model sensitivity maintained in fine-tuned variants
   - Enables pre-computed sensitivity reuse

5. **Layer Position Patterns**:
   - **Start layers**: Higher sensitivity (model initialization effects)
   - **End layers**: Increased sensitivity (output criticality)
   - **Middle layers**: Generally more stable

</div>
</div>

---

### **Practical Implications:**
- **Pre-computation feasible**: Metrics can be calculated once per model family
- **Generalization**: Transfer sensitivity patterns across similar architectures
- **Stability**: Reliable basis for production quantization systems

---

# Performance Analysis: Memory vs Accuracy Trade-offs


### **3-bit Quantization (Most Challenging):**
- **Highest gains**: Up to 9% perplexity reduction
- **Critical benefit**: Extreme quantization where every bit matters
- **SensiBoost excels**: Maximum performance at challenging bit budgets

### **4-bit Quantization (Practical Range):**
- **Solid improvements**: 5-7% perplexity reduction typical
- **Balanced trade-off**: Good performance with manageable memory increase
- **Both methods effective**: Consistent gains across model sizes

### **Higher Bit Budgets (4.25+):**
- **Diminishing returns**: Flatter improvement curves
- **Less critical**: Base quantization already good quality
- **Still beneficial**: Marginal gains with minimal overhead

<div class="highlight">

**Key Finding**: Greatest benefits in challenging quantization scenarios where layer sensitivity matters most

</div>

---

# Broader Impact & Applications

## **Practical Deployment Considerations**

<div class="two-columns">
<div>

### **Production Benefits:**
- 🚀 **Easy integration**: Drop-in enhancement for existing methods
- 💾 **Memory efficient**: Minimal overhead for significant gains
- ⚡ **Deployment ready**: Tested on real model families
- 🔧 **Flexible control**: Tunable memory-accuracy trade-offs

### **Research Applications:**
- 🔬 **Layer analysis**: Better understanding of quantization sensitivity
- 📊 **Model characterization**: Sensitivity as model property
- 🎯 **Architecture insights**: Design implications for quantization-friendly models

</div>
<div>

### **Industry Applications:**
- 📱 **Mobile deployment**: Better efficiency for edge devices
- ☁️ **Cloud optimization**: Reduced serving costs
- 🏭 **Production systems**: Improved model quality at same memory budget
- 🔄 **Model compression**: Enhanced quantization pipelines

### **Future Directions:**
- 🏗️ **Architecture design**: Quantization-aware model architectures
- 🎯 **Dynamic allocation**: Runtime sensitivity-based adjustment
- 📊 **Multi-modal extension**: Vision and language model applications

</div>
</div>

---

# Limitations & Future Work

## **Current Constraints & Research Opportunities**

### **SensiBoost Limitations:**
- **Computational cost**: Requires calibration data and forward passes
- **Architecture dependency**: Model-specific sensitivity calculation
- **Scaling challenges**: Less effective on very large models (13B+)

### **KurtBoost Limitations:**  
- **Indirect measurement**: Kurtosis as proxy for quantization difficulty
- **Statistical assumption**: Relies on weight distribution characteristics
- **Moderate improvements**: Generally smaller gains than sensitivity-based approach

---

### **Research Extensions:**
- **Broader evaluation**: Additional quantization methods (GPTQ, AWQ, BnB)
- **End-to-end metrics**: IFEval, BBH, MATH, GPQA benchmarks
- **Multi-modal models**: Vision-language model applications
- **Dynamic methods**: Runtime adaptation based on input characteristics

---

# Conclusion

## **Layer-Sensitive Quantization: A New Paradigm**

<div class="highlight">

**Core Achievement**: Demonstrated that layer-wise sensitivity analysis enables superior quantization accuracy with minimal memory overhead

</div>

### **Key Contributions:**
- 🎯 **Empirical discovery**: Layer sensitivity patterns are robust and transferable
- 🔍 **Algorithmic innovation**: Outlier detection for sensitive layer identification
- 📊 **Performance validation**: Up to 9% perplexity improvement with 2% memory increase
- ⚡ **Practical solution**: Ready for integration with existing quantization methods

### **Scientific Impact:**
- **New understanding**: Quantization difficulty varies systematically across layers
- **Practical framework**: Layer-sensitive allocation beats uniform approaches
- **Robust methodology**: Consistent across model families and datasets
- **Efficiency breakthrough**: Significant gains with minimal overhead

---

### **Future Vision:**
Next-generation quantization systems should incorporate **layer-sensitivity analysis** as a standard component for optimal memory-accuracy trade-offs 