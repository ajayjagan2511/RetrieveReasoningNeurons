# Joint Attribution Score (JAS) Algorithm: Complete Step-by-Step Explanation

## **Overview**
The Joint Attribution Score (JAS) algorithm finds the most influential neuron **path** across multiple layers that collectively contribute to the model's reasoning ability (CoT). Unlike Individual Attribution Score (AS) which finds important neurons independently in each layer, JAS considers the **joint effect** of neurons working together across layers.

---

## **1. High-Level Algorithm Flow**

```
Input: Prompts (with/without CoT), Model, Target layers
Output: Neuron path [(layer, neuron, score), ...]

For each example:
  Initialize empty path = []
  For each layer L in analysis window:
    For each possible neuron N in layer L:
      Compute joint attribution of (path + N) 
      Select neuron with highest joint attribution
    Add best neuron to path
  Return final path
```

---

## **2. Detailed Step-by-Step Breakdown**

### **Step 1: Initialization and Setup**
```python
def get_jas_path_for_batch(idxs, prompts_without_context, prompts_with_context, answers, ...):
    # 1.1: Tokenize inputs
    wo_tokenized = tokenizer(prompts_without_context, ...)  # Without CoT
    w_tokenized = tokenizer(prompts_with_context, ...)      # With CoT
    
    # 1.2: Determine analysis layers
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)  # e.g., layer 24 for 32-layer model
    layer_end = num_layers                                      # e.g., layer 32
    
    # 1.3: Process each example individually (path dependency prevents full batching)
    for batch_idx in range(batch_size):
        # Initialize path structures for this example
        analysis_path = []                      # Selected neurons: [[neuron_1], [neuron_2], ...]
        analysis_path_w_activations = []        # With-CoT activations for each layer
        analysis_path_wo_activations = []       # Without-CoT activations for each layer
```

### **Step 2: Layer-Progressive Neuron Selection**
For each layer in the analysis window (e.g., layers 24-31):

```python
for tgt_layer in range(layer_start, layer_end):  # Progressive layer selection
```

#### **Step 2.1: Extract Layer Activations**
```python
# 2.1.1: Get without-CoT activations for current layer
wo_hook = mlp_layer.register_forward_hook(wo_forward_hook_fn)
wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
wo_ffn_activations = wo_ffn_activations_dict['input']

# 2.1.2: Get with-CoT activations for current layer  
w_hook = mlp_layer.register_forward_hook(w_forward_hook_fn)
w_outputs = model(input_ids=w_input_ids, attention_mask=w_attention_mask)
w_ffn_activations = w_ffn_activations_dict['input']

# 2.1.3: Extract answer token activations
wo_seq_activ = wo_ffn_activations[0]  # Shape: (seq_len, hidden_size)
w_seq_activ = w_ffn_activations[0]    # Shape: (seq_len, hidden_size)

# 2.1.4: Average across answer token positions
gen_start_wo = wo_seq_activ.shape[0] - len(gold_label_ids)
gen_start_w = w_seq_activ.shape[0] - len(gold_label_ids)
wo_layer_activ = wo_seq_activ[gen_start_wo:gen_start_wo+len(gold_label_ids)].mean(dim=0).unsqueeze(0)
w_layer_activ = w_seq_activ[gen_start_w:gen_start_w+len(gold_label_ids)].mean(dim=0).unsqueeze(0)
```

#### **Step 2.2: Create Integration Paths**
```python
# 2.2.1: Create integration path for current layer (wo → w)
scaled_weights, weights_step = scaled_input(wo_layer_activ, w_layer_activ, args.steps, args.num_batch)
# This creates: [wo_activ, wo_activ + step*1, wo_activ + step*2, ..., w_activ]
# Shape: (steps, hidden_size)

# 2.2.2: Create integration paths for all previous layers in the path
path_scaled_weights = []
path_weights_steps = []
if analysis_path_w_activations:  # If we have previous layers
    for layer_idx in range(len(analysis_path_w_activations)):
        wo_activ = analysis_path_wo_activations[layer_idx]
        w_activ = analysis_path_w_activations[layer_idx] 
        layer_scaled_weights, layer_weights_step = scaled_input(wo_activ, w_activ, args.steps, args.num_batch)
        path_scaled_weights.append(layer_scaled_weights)
        path_weights_steps.append(layer_weights_step)

path_scaled_weights.append(scaled_weights)  # Add current layer
```

#### **Step 2.3: Joint Attribution Computation** 
This is the **core** of JAS - evaluating each neuron's contribution in the context of the existing path:

```python
layer_grad_accum = torch.zeros_like(w_layer_activ[0])  # Accumulate gradients for all neurons

# 2.3.1: Process integration steps in batches
for j in range(0, args.steps, args.batch_size_per_inference):
    batch_activations = scaled_weights[j:j + args.batch_size_per_inference]
    batch_activations.requires_grad_(True)
    
    # 2.3.2: Create model inputs
    batched_w_input = w_input_ids.repeat(batch_activations.shape[0], 1)
    batched_w_mask = w_attention_mask.repeat(batch_activations.shape[0], 1)
```

#### **Step 2.4: Multi-Layer Hook Injection** 
This is where JAS differs fundamentally from AS - it injects activations for **all layers in the path simultaneously**:

```python
hooks = []

# 2.4.1: Hook for all PREVIOUS layers in the path
for path_layer_idx, path_weights in enumerate(path_scaled_weights[:-1]):
    actual_layer_idx = layer_start + path_layer_idx  # e.g., layer 24, 25, 26...
    selected_neuron_for_layer = analysis_path[path_layer_idx][0]  # Previously selected neuron
    
    def create_path_hook(layer_weights, layer_idx, selected_neuron):
        def path_hook_fn(module, inp):
            inp0 = inp[0].clone()
            # Get batch of integration steps for this layer
            path_batch_weights = layer_weights[j:j + args.batch_size_per_inference]
            
            # Inject ONLY the selected neuron for this layer
            for token_idx in range(len(gold_label_ids)):
                pos_idx = gen_start_w + token_idx
                if pos_idx < inp0.shape[1]:
                    # KEY: Only modify the selected neuron dimension
                    inp0[:path_batch_weights.shape[0], pos_idx, selected_neuron] = path_batch_weights[:, selected_neuron]
            return (inp0,)
        return path_hook_fn
    
    path_mlp_layer = get_mlp_layer(model, arch_info, actual_layer_idx)
    hook = path_mlp_layer.register_forward_pre_hook(create_path_hook(...))
    hooks.append(hook)

# 2.4.2: Hook for CURRENT layer (all neurons evaluated)
def current_layer_hook_fn(module, inp):
    inp0 = inp[0].clone()
    for token_idx in range(len(gold_label_ids)):
        pos_idx = gen_start_w + token_idx
        if pos_idx < inp0.shape[1]:
            # KEY: Inject ALL neurons for current layer (to evaluate each one)
            inp0[:batch_activations.shape[0], pos_idx, :] = batch_activations
    return (inp0,)

current_hook = mlp_layer.register_forward_pre_hook(current_layer_hook_fn)
hooks.append(current_hook)
```

#### **Step 2.5: Forward Pass and Loss Computation**
```python
# 2.5.1: Forward pass with all hooks active
outputs = model(input_ids=batched_w_input, attention_mask=batched_w_mask)

# 2.5.2: Compute loss for all gold answer tokens
total_loss = 0
for token_idx, token_id in enumerate(gold_label_ids):
    pos_idx = gen_start_w + token_idx - 1  # Position to predict next token
    if pos_idx >= 0 and pos_idx < outputs.logits.shape[1]:
        logits = outputs.logits[:, pos_idx, :]  # Shape: (batch_size, vocab_size)
        probs = F.softmax(logits, dim=-1)
        token_probs = probs[:, token_id]         # Probability of correct token
        total_loss += token_probs.mean()         # Accumulate probability

# 2.5.3: Compute gradients w.r.t. current layer activations
if total_loss > 0:
    grads = torch.autograd.grad(total_loss, batch_activations, retain_graph=True)[0]
    layer_grad_accum += grads.sum(dim=0)  # Accumulate across integration steps
```

#### **Step 2.6: Neuron Selection**
```python
# 2.6.1: Compute final attribution for each neuron
if layer_grad_accum.sum() != 0:
    layer_attribution = layer_grad_accum * weights_step[0]  # Apply integration step size
    selected_neuron = torch.argmax(layer_attribution).item()  # Select highest attribution
else:
    # Fallback: highest activation difference (same as AS)
    activation_diff = (w_layer_activ - wo_layer_activ).abs()
    selected_neuron = torch.argmax(activation_diff).item()

# 2.6.2: Add to path
analysis_path.append([selected_neuron])
analysis_path_w_activations.append(w_layer_activ)
analysis_path_wo_activations.append(wo_layer_activ)
```

---

## **3. Key Algorithmic Insights**

### **3.1: Why JAS is "Joint"**
```
Layer 24: Inject selected_neuron_24 at integration step i
Layer 25: Inject selected_neuron_25 at integration step i  
Layer 26: Inject selected_neuron_26 at integration step i
Layer 27: Evaluate ALL neurons with path context from layers 24-26

The gradient for neuron_j in layer 27 reflects its contribution 
GIVEN that neurons (24,25,26) are already in the path.
```

### **3.2: Path Dependency**
```python
# Layer N selection depends on layers 0...N-1 selections
# This is why JAS cannot be fully parallelized like AS
for layer in [24, 25, 26, 27]:
    for neuron in layer:
        attribution[neuron] = compute_joint_attribution(
            existing_path + [neuron],  # Path dependency
            model, inputs
        )
    best_neuron = argmax(attribution)
    existing_path.append(best_neuron)  # Update path
```

### **3.3: Integration Consistency**
```python
# Both path layers and current layer integrate wo → w
# This ensures fair comparison of attributions
for each_layer_in_path:
    integration_path = wo_activation → w_activation  # Same as AS
    
# Current layer also integrates wo → w  
current_integration = wo_activation → w_activation  # Consistent with AS
```

---

## **4. Mathematical Formulation**

### **4.1: Attribution Computation**
```
For path P = [n₁, n₂, ..., nₖ] and candidate neuron nₖ₊₁:

JAS(P + nₖ₊₁) = ∫₀¹ ∇ₓₖ₊₁ f(x₁(α), x₂(α), ..., xₖ₊₁(α)) × (xₖ₊₁¹ - xₖ₊₁⁰) dα

Where:
- xᵢ(α) = xᵢ⁰ + α(xᵢ¹ - xᵢ⁰)  [integration path for layer i]
- xᵢ⁰ = without-CoT activation for neuron nᵢ in layer i
- xᵢ¹ = with-CoT activation for neuron nᵢ in layer i  
- f() = model's output probability for correct answer
```

### **4.2: Discrete Implementation**
```python
# Discretize integral with S steps
for s in range(args.steps):
    alpha = s / args.steps
    
    # Set activations for all layers in path
    for i, layer_idx in enumerate(path_layers):
        neuron_idx = analysis_path[i][0]
        x_i_alpha = wo_activations[i] + alpha * (w_activations[i] - wo_activations[i])
        inject_activation(layer_idx, neuron_idx, x_i_alpha)
    
    # Set activation for current layer (all neurons)
    x_current_alpha = wo_current + alpha * (w_current - wo_current)
    inject_activation(current_layer, :, x_current_alpha)
    
    # Compute gradient
    loss = model_forward()
    grad = compute_gradient(loss, x_current_alpha)
    gradients.append(grad)

# Final attribution
attribution = sum(gradients) * step_size
```

---

## **5. Example Walkthrough**

Let's trace through a concrete example:

```
Model: 32 layers, analyzing last 4 layers (28, 29, 30, 31)
Example: "What is 15 + 23?" → "15 + 23 = 38"
Answer tokens: ["38"]
```

### **Layer 28 (First layer)**
```
1. Extract activations: wo_28, w_28 (both shape: [1, 4096])
2. Create integration path: [wo_28, wo_28+step, ..., w_28] (25 steps)
3. No previous path, so only inject current layer
4. For each integration step:
   - Inject scaled activation into layer 28
   - Forward pass: compute P("38" | input)  
   - Backward pass: compute ∇[layer_28_activations] P("38")
5. Sum gradients: grad_28 (shape: [4096])
6. Select neuron: argmax(grad_28 * step_size) → neuron 1247
7. Path = [(28, 1247)]
```

### **Layer 29 (Second layer)**  
```
1. Extract activations: wo_29, w_29
2. Create integration paths:
   - Layer 28: [wo_28, wo_28+step, ..., w_28] 
   - Layer 29: [wo_29, wo_29+step, ..., w_29]
3. For each integration step:
   - Inject scaled activation for neuron 1247 in layer 28
   - Inject scaled activation for ALL neurons in layer 29
   - Forward pass: compute P("38" | input)
   - Backward pass: compute ∇[layer_29_activations] P("38")
4. Sum gradients: grad_29
5. Select neuron: argmax(grad_29 * step_size) → neuron 892
6. Path = [(28, 1247), (29, 892)]
```

### **Layer 30 (Third layer)**
```
1. Integration paths for layers 28, 29, 30
2. For each integration step:
   - Inject neuron 1247 in layer 28
   - Inject neuron 892 in layer 29  
   - Inject ALL neurons in layer 30
   - Compute joint attribution for each neuron in layer 30
3. Select best neuron → neuron 3401
4. Path = [(28, 1247), (29, 892), (30, 3401)]
```

### **Layer 31 (Final layer)**
```
1. Integration paths for layers 28, 29, 30, 31
2. For each integration step:
   - Inject neuron 1247 in layer 28
   - Inject neuron 892 in layer 29
   - Inject neuron 3401 in layer 30
   - Inject ALL neurons in layer 31
   - Compute joint attribution considering full path context
3. Select best neuron → neuron 156
4. Final Path = [(28, 1247), (29, 892), (30, 3401), (31, 156)]
```

---

## **6. Key Differences from Individual AS**

| Aspect | Individual AS | Joint AS (JAS) |
|--------|---------------|----------------|
| **Neuron Selection** | Independent per layer | Path-dependent |
| **Integration Context** | Single neuron only | Full path context |
| **Hook Injection** | One layer at a time | Multiple layers simultaneously |
| **Parallelization** | Fully parallelizable | Sequential due to path dependency |
| **Attribution Meaning** | Individual neuron importance | Joint path importance |
| **Computational Cost** | O(layers × neurons) | O(layers × neurons × path_length) |

---

## **7. Algorithmic Complexity**

```
Time Complexity:
- Layers: L (e.g., 8)  
- Integration steps: S (e.g., 25)
- Batch size per inference: B (e.g., 4)
- Forward passes per layer: S/B (e.g., 25/4 ≈ 7)
- Total forward passes: L × S/B = 8 × 7 = 56 per example

Space Complexity:
- Activations storage: O(L × hidden_size)
- Integration paths: O(L × S × hidden_size)
- Gradients: O(S × hidden_size)
```

This is why JAS is computationally more expensive than AS, but provides richer information about neuron interactions across layers.

The algorithm progressively builds a path of influential neurons, where each selection considers the joint effect with all previously selected neurons, leading to a more coherent and contextually-aware neuron path for understanding the model's reasoning process.
