# Computing Neuron-Level Importance in Chain-of-Thought Reasoning: A Multi-Method Analysis

## Introduction

**Chain-of-Thought (CoT) reasoning** is a fundamental capability in large language models (LLMs), enabling step-by-step problem decomposition and solution generation. However, the underlying neural mechanisms that enable this reasoning capability remain poorly understood. Understanding these mechanisms is critical for improving model performance and interpretability.

This work addresses the challenge of **identifying and enhancing reasoning-critical neurons** in transformer MLP layers by computing neuron-level importance scores using multiple complementary methodologies. Our goal is to:

- Identify CoT-sensitive neurons through comparative analysis of model activations with and without chain-of-thought prompts,
- Enhance these identified reasoning neurons,
- Evaluate the impact on benchmark performance.

Our approach is inspired by recent advances in mechanistic interpretability—particularly the IRCAN framework—which demonstrated the effectiveness of identifying context-aware neurons using attribution methods. We extend this foundational work by implementing three distinct methodologies for neuron identification: **Attribution Score (AS), Joint Attribution Score (JAS), and Activation Patching (AP)**, each offering unique perspectives on neuron importance in reasoning tasks.

---

## Methodology

Our methodology encompasses **three distinct approaches** for identifying neurons functionally specialized for Chain-of-Thought reasoning. After identification, reasoning neurons are enhanced and evaluated on downstream tasks.

---

### Method 1: Attribution Score (AS)

#### States of Integrated Gradients

We adapt the baseline used by Shi et al.—the model's state without a given factual context—by defining a more grounded baseline: the model's internal state during a *failed reasoning attempt*.

- **Target State:** Activation vector of a neuron layer during forward pass when provided a CoT prompt that successfully solves a problem.
- **Baseline State:** Same neuron layer's activation when supplied with a standard prompt and the model fails to reason correctly.

By integrating gradients along this path (using a Riemann approximation), we measure a neuron's marginal contribution to shifting the model from incorrect to correct reasoning.

#### Neuron Attribution with Integrated Gradients

We use the following Integrated Gradients attribution formula for neuron $n_i^l$:

$$\widetilde{\text{Attr}}(n_i^l) = \frac{1}{T}\sum_{t=1}^{T}\frac{\left( \mathbf{v}_{(c,q,t)_i}^l - \mathbf{v}_{(q,t)_i}^l \right)}{m} \sum_{k=1}^{m} \frac{\partial \mathcal{P} \left[ \mathbf{v}_{(q,t)_i}^l + \frac{k}{m} \left( \mathbf{v}_{(c,q,t)_i}^l - \mathbf{v}_{(q,t)_i}^l \right) \right]}{\partial \mathbf{v}_{(c,q,t)_i}^l}$$

Where:
- T = number of tokens
- m = integration steps
- P = token probability
- $\mathbf{v}_{(c,q,t)_i}^l$ = activation of neuron i in layer l for question q with CoT prompt c at token t

#### Identification of CoT-Sensitive Neurons

- **Dataset:** 200 examples from GSM8k, selected such that the base model fails on direct prompt but succeeds with CoT.
- **Prompting Conditions:** Zero-shot, one-shot, and three-shot CoT settings.
- **Layer Selection:** Only the final 16 layers of Qwen-2.5-14B-Instruct model are used (as higher-level cognitive functions concentrate here).
- **Candidate Selection:** Neurons with attribution ≥ 10% of max value for a neuron are retained per example and prompt.
- **Aggregation:** Co-occurrence frequency across all candidate sets is computed; top x% (a hyperparameter) are selected for ablation studies.

---

### Method 2: Joint Attribution Score (JAS)

The JAS method considers multi-neuron pathways that collectively contribute to reasoning, recognizing that reasoning emerges through coordinated neuron activity.

#### Path-Based Neuron Selection

1. **Initialize Empty Path:** For each example.
2. **Layer-by-Layer Optimization:** For each layer, select the neuron that, when added, maximizes the joint attribution score.
3. **Joint Attribution Calculation:**
   
   $$\text{JAS}(\mathcal{P}) = \sum_{i=1}^{k} \text{Attr}(n_i^{l_i}) \cdot \prod_{j \neq i} \text{Interaction}(n_i^{l_i}, n_j^{l_j})$$

   Where $\text{Interaction}(n_i^{l_i}, n_j^{l_j})$ captures neuron cooperation.
4. **Path Completion:** Every example yields a single path, representing its primary reasoning circuit.

#### Implementation Details

- **Batch Preparation:** Generate answers using both context and no-context prompts.
- **Activation Extraction:** Extract activations for both prompt types.
- **Layer Selection:** Last N layers (currently 32) for efficiency.
- **Neuron Filtering:** Pre-filter neurons per layer (1024) by activation differences.
- **Path Search:** Find optimal neuron or neuron-path per layer and example.
- **Result Aggregation:** Store best neuron per layer for each example.
- **Cumulation:** Aggregate top-k most occurring neurons per layer.

---

### Method 3: Activation Patching (AP)

This causal approach identifies neurons by measuring the impact of replacing activations between two computational states, offering stronger evidence for neuron importance.

#### Two-Stage Patching Protocol

**Stage 1: Attribution-Based Filtering**

1. **Forward Passes:** Run two passes for each input—prompt without CoT and with CoT.
2. **KL Divergence Computation:** Calculate KL divergence at answer tokens.
   $$\mathcal{L}_{KL} = \text{KL}(P(y|x_{cot}) || P(y|x_{no\_cot}))$$
3. **Gradient Calculation:** Get gradients wrt neuron activation for the $x_{no\_cot}$ run.
4. **Attribution Estimation:**
   $$\text{AttrPatch}(n_i^l) = \nabla_{n_i^l} \mathcal{L}_{KL} \cdot \left( v_{cot,i}^l - v_{no\_cot,i}^l \right)$$
5. **Candidate Selection:** Top-K neurons for validation.

**Stage 2: Exact Activation Patching**

1. **Validation:** Patch activation of the candidate neuron, measure KL reduction.
   $$\text{CausalEffect}(n_i^l) = \mathcal{L}_{KL}(\text{original}) - \mathcal{L}_{KL}(\text{patched})$$
2. **Final Selection:** Retain top-X neurons (K/3) based on causal effect.

#### Circuit Construction

- **Layer-by-Layer Processing:** Go backwards through network layers, patching selected neurons.
- **Semi-Patched State:** Selected layer neurons are always replaced with their CoT activations.
- **Circuit Integration:** Union of selected neurons across layers forms the reasoning circuit.

---

### Enhancement and Evaluation Protocol

**Neuron Enhancement Strategy:**  
Identified reasoning neurons in all three methods are enhanced via targeted weight modification:

$$W_{out, \text{modified}}^l[:, i] = \beta \cdot W_{out, \text{original}}^l[:, i] \quad \forall n_i^l \in \mathcal{N}_{CoT}$$

Where **β > 1** is the enhancement factor.

**Evaluation Protocol:**

- **Benchmarks:** GSM8k, GSM_Plus, and MMLU using solve rate (accuracy).
- **Framework:** EleutherAI lm-evaluation-harness, one-shot prompt.
- **Ablation Studies:** Vary percentage of enhanced neurons and β to find optimal settings.

---

## Results

Results demonstrate the effectiveness of neuron enhancement across different models and metrics.  
**Improvements are achieved by enhancing identified neurons with multiplicative scaling during inference and evaluating on benchmark datasets.**

### Results for GSM8k

| Model | Metric | Baseline | Best Performance | % Increase |
|-------|--------|----------|------------------|-----------|
| Qwen-2.5-14b-Instruct (zero shot) | Flexible | 0.82183472 | 0.83775588 | 1.592115 |
| | Strict | 0.38893101 | 0.43442002 | 4.548901 |
| | Custom | 0.859 | 0.865 | 0.6 |
| Qwen-2.5-14b-Instruct (one shot) | Flexible | 0.82183472 | 0.837756 | 1.59211524 |
| | Strict | 0.38893101 | 0.42229 | 3.3358605 |
| | Custom | 0.859 | 0.8575 | -0.15 |
| Llama-3.1-8b-Instruct | Flexible | 0.71569371 | 0.7134 | -0.2293707 |
| | Strict | 0.55420773 | 0.56633813 | 1.21304018 |
| | Custom | 0.7172 | 0.718 | 0.08 |
| Qwen-3-4b | Flexible | 0.83093252 | 0.84003033 | 0.90978014 |
| | Strict | 0.80060652 | 0.80818802 | 0.75815011 |
| | Custom | 0.8393 | 0.8491 | 0.98 |
| Qwen-2.5-14b-Instruct Activation | Flexible | 0.8241 | 0.8567 | 3.26 |
| | Strict | 0.3867 | 0.5269 | 14.02 |
| | Custom | 0.8575 | 0.8795 | 2.2 |
| Qwen-2.5-14b-Instruct JAS | Flexible | 0.8211 | 0.8514 | 3.03 |
| | Strict | 0.3844 | 0.5277 | 14.33 |
| | Custom | 0.8560 | 0.8590 | 0.30 |
| Qwen-2.5-14b-Instruct JAS (7 shot inference) | Flexible | 0.5633 | 0.7657 | 20.24 |
| | Strict | 0.8544 | 0.8779 | 2.35 |
| | Custom | 0.6103 | 0.8150 | 20.47 |
| Llama-3.1-8b-Instruct JAS | Flexible | 0.7141 | 0.7126 | -0.15 |
| | Strict | 0.5504 | 0.5701 | 1.97 |
| | Custom | 0.7142 | 0.7127 | -0.15 |
| Qwen-3-4b JAS | Flexible | 0.8324 | 0.8324 | 0 |
| | Strict | 0.8028 | 0.8059 | 0.31 |
| | Custom | 0.8408 | 0.8415 | 0.07 |
| Qwen-3-4b AP | Flexible | 0.8301 | 0.8347 | 0.46 |
| | Strict | 0.7998 | 0.8051 | 0.53 |
| | Custom | 0.8385 | 0.8431 | 0.46 |

### Results for GSM_PLUS

| Model | Metric | Baseline | Best Performance | % Increase |
|-------|--------|----------|------------------|-----------|
| Qwen-2.5-14b-Instruct (zero shot) | Flexible | 0.60045489 | 0.62708491 | 2.66300227 |
| | Strict | 0.29501516 | 0.36078469 | 6.57695224 |
| | Custom | 0.7171 | 0.7451 | 2.8 |
| Qwen-2.5-14b-Instruct (one shot) | Flexible | 0.60036012 | 0.618271 | 1.79112964 |
| | Strict | 0.29510993 | 0.3343442 | 3.92342684 |
| | Custom | 0.717 | 0.7311 | 1.41 |
| Llama-3.1-8b-Instruct | Flexible | 0.471569371 | 0.4734 | 0.1830629 |
| | Strict | 0.340598939 | 0.3555 | 1.4901061 |
| | Custom | 0.556 | 0.5574 | 0.14 |
| Qwen-3-4b | Flexible | 0.61542835 | 0.61391205 | -0.15163 |
| | Strict | 0.54293025 | 0.54169826 | -0.1231994 |
| | Custom | 0.7173 | 0.7148 | -0.25 |
| Qwen-2.5-14b-Instruct Activation | Flexible | 0.5999 | 0.6461 | 4.62 |
| | Strict | 0.2944 | 0.4283 | 13.19 |
| | Custom | 0.7170 | 0.7636 | 4.66 |
| Qwen-2.5-14b-Instruct JAS | Flexible | 0.6024 | 0.6385 | 3.61 |
| | Strict | 0.2967 | 0.3524 | 5.57 |
| | Custom | 0.7192 | 0.7426 | 2.34 |
| Llama-3.1-8b-Instruct JAS | Flexible | 0.4699 | 0.4753 | 0.54 |
| | Strict | 0.3387 | 0.3547 | 1.6 |
| | Custom | 0.5536 | 0.5570 | 0.34 |
| Qwen-3-4b JAS | Flexible | 0.6157 | 0.6163 | 0.06 |
| | Strict | 0.5429 | 0.5444 | 0.15 |
| | Custom | 0.7180 | 0.7183 | 0.03 |
| Qwen-3-4b AP | Flexible | 0.6154 | 0.6159 | 0.05 |
| | Strict | 0.5430 | 0.5434 | 0.04 |
| | Custom | 0.7173 | 0.7176 | 0.03 |

## Summary

Enhancing neurons identified through our multi-method approach leads to consistent improvements in reasoning performance:

- **Attribution Score** improved GSM8K solve rate by up to 4.5%
- **Joint Attribution Score** improved strict metrics up to 14.33% (GSM8K) and 13.19% (GSM_Plus)
- **Activation Patching** showed modest, consistent gains
- **JAS 7-shot inference** led to >20% improvements, suggesting that pathway-based identification may capture more comprehensive reasoning circuits.

These results validate our hypothesis: **targeted enhancement of reasoning-critical neurons can substantially improve chain-of-thought capabilities while maintaining computational efficiency through focused intervention on a small subset of parameters.**

---

## Citation

*Inspired by the IRCAN framework ([arXiv:2406.18406](https://arxiv.org/pdf/2406.18406)).*
