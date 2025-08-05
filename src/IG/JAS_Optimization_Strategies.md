# JAS Speed Optimization Strategies

## Current JAS Bottlenecks Analysis

### 1. **Sequential Example Processing**
```python
# BOTTLENECK: Each example processed individually
for batch_idx in range(batch_size):  # Cannot parallelize
    # Full JAS computation per example
```

### 2. **Redundant Activation Extraction**
```python
# BOTTLENECK: 2 forward passes per layer per example
for tgt_layer in range(layer_start, layer_end):  # 8 layers
    for batch_idx in range(batch_size):           # 4 examples
        wo_hook = mlp_layer.register_forward_hook(...)
        wo_outputs = model(...)  # Forward pass 1
        w_hook = mlp_layer.register_forward_hook(...)  
        w_outputs = model(...)   # Forward pass 2
# Total: 8 layers × 4 examples × 2 = 64 forward passes just for activations!
```

### 3. **Excessive Hook Operations**
```python
# BOTTLENECK: Hook registration per integration step
for j in range(0, args.steps, args.batch_size_per_inference):  # ~13 batches
    hooks = []
    for path_layer_idx in range(len(path_layers)):  # ~4 path layers
        hook = mlp_layer.register_forward_pre_hook(...)  # EXPENSIVE
        hooks.append(hook)
    # ... computation ...
    for hook in hooks:
        hook.remove()  # EXPENSIVE
# Total: ~13 × 4 = 52 hook operations per layer per example
```

---

## **Optimization Strategy 1: Batch Activation Pre-extraction**

Instead of extracting activations per example, pre-extract ALL activations:

```python
def get_jas_path_for_batch_optimized(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info):
    
    batch_size = len(idxs)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    layer_indices = list(range(layer_start, layer_end))
    
    # OPTIMIZATION 1: Pre-extract ALL activations (2 forward passes total)
    wo_activations, w_activations, wo_tokenized, w_tokenized = get_batched_activations_optimized(
        model, tokenizer, prompts_without_context, prompts_with_context, 
        answers, layer_indices, arch_info, device
    )
    
    # OPTIMIZATION 2: Process examples in parallel where possible
    results = []
    for batch_idx in range(batch_size):
        example_result = compute_jas_path_single_example_optimized(
            batch_idx, wo_activations, w_activations, wo_tokenized, w_tokenized,
            answers[batch_idx], layer_indices, args, model, tokenizer, device, arch_info
        )
        results.append(example_result)
    
    return results
```

---

## **Optimization Strategy 2: Cached Integration Paths**

Pre-compute integration paths to avoid repeated computation:

```python
def compute_jas_path_single_example_optimized(
    batch_idx, wo_activations, w_activations, wo_tokenized, w_tokenized,
    answer, layer_indices, args, model, tokenizer, device, arch_info):
    
    # OPTIMIZATION 3: Pre-compute all integration paths
    integration_cache = {}
    for layer_idx in layer_indices:
        wo_seq = wo_activations[layer_idx][batch_idx]
        w_seq = w_activations[layer_idx][batch_idx]
        
        # Extract answer token activations
        wo_avg, w_avg = extract_answer_activations(wo_seq, w_seq, answer, ...)
        
        # Pre-compute integration path
        scaled_weights, weights_step = scaled_input(wo_avg, w_avg, args.steps, args.num_batch)
        scaled_weights.requires_grad_(True)
        
        integration_cache[layer_idx] = {
            'scaled_weights': scaled_weights,
            'weights_step': weights_step,
            'wo_avg': wo_avg,
            'w_avg': w_avg
        }
    
    # Progressive path building with cached integrations
    analysis_path = []
    
    for current_layer_idx in layer_indices:
        # OPTIMIZATION 4: Batch all integration steps at once
        selected_neuron = select_best_neuron_batched(
            current_layer_idx, analysis_path, integration_cache,
            args, model, device, arch_info, batch_idx, answer
        )
        analysis_path.append([selected_neuron])
    
    return format_jas_results(analysis_path, layer_indices, ...)
```

---

## **Optimization Strategy 3: Vectorized Neuron Evaluation**

Instead of evaluating neurons implicitly, make it explicit and vectorized:

```python
def select_best_neuron_batched(
    current_layer_idx, analysis_path, integration_cache, 
    args, model, device, arch_info, batch_idx, answer):
    
    current_cache = integration_cache[current_layer_idx]
    scaled_weights = current_cache['scaled_weights']
    
    # OPTIMIZATION 5: Evaluate top-K neurons instead of all neurons
    # Pre-filter neurons by activation magnitude
    activation_diff = (current_cache['w_avg'] - current_cache['wo_avg']).abs()
    top_k = min(512, activation_diff.shape[-1])  # Evaluate top 512 neurons only
    top_neuron_indices = torch.topk(activation_diff.squeeze(), top_k).indices
    
    # OPTIMIZATION 6: Batch integration steps more aggressively
    large_batch_size = min(16, args.steps)  # Larger batches
    
    neuron_attributions = []
    
    for neuron_idx in top_neuron_indices:
        neuron_attribution = compute_neuron_attribution_fast(
            neuron_idx, current_layer_idx, analysis_path, integration_cache,
            scaled_weights, large_batch_size, args, model, device, arch_info
        )
        neuron_attributions.append(neuron_attribution)
    
    # Select best neuron from top-k
    best_idx = torch.argmax(torch.tensor(neuron_attributions))
    return top_neuron_indices[best_idx].item()
```

---

## **Optimization Strategy 4: Compiled Hook Functions**

Use torch.compile for hook functions:

```python
@torch.compile
def create_optimized_injection_hook(path_data, current_weights, gold_positions):
    """Compiled hook function for faster execution."""
    def injection_hook(module, inp):
        inp0 = inp[0].clone()
        
        # Vectorized injection for all path layers
        for layer_info in path_data:
            layer_weights = layer_info['weights']
            selected_neuron = layer_info['neuron']
            positions = layer_info['positions']
            
            # Vectorized position updates
            inp0[positions[:, 0], positions[:, 1], selected_neuron] = layer_weights
        
        # Current layer injection
        inp0[gold_positions[:, 0], gold_positions[:, 1], :] = current_weights
        
        return (inp0,)
    return injection_hook
```

---

## **Optimization Strategy 5: Approximate JAS**

For significant speedup, use approximation techniques:

```python
def approximate_jas_fast(
    current_layer_idx, analysis_path, integration_cache,
    args, model, device, arch_info):
    
    # OPTIMIZATION 7: Reduced integration steps for speed
    fast_steps = max(5, args.steps // 5)  # Use 5x fewer steps
    
    # OPTIMIZATION 8: Sample neurons instead of evaluating all
    current_cache = integration_cache[current_layer_idx] 
    activation_diff = (current_cache['w_avg'] - current_cache['wo_avg']).abs()
    
    # Sample top-k neurons with probability proportional to activation difference
    k = min(64, activation_diff.shape[-1] // 10)  # Sample 10% of neurons
    probs = F.softmax(activation_diff.squeeze(), dim=-1)
    sampled_neurons = torch.multinomial(probs, k, replacement=False)
    
    # OPTIMIZATION 9: Single forward pass for all sampled neurons
    attributions = evaluate_neurons_single_pass(
        sampled_neurons, current_layer_idx, analysis_path,
        integration_cache, fast_steps, args, model, device, arch_info
    )
    
    best_idx = torch.argmax(attributions)
    return sampled_neurons[best_idx].item()
```

---

## **Optimization Strategy 6: Memory-Efficient Chunking**

Process multiple examples in small chunks:

```python
def get_jas_path_chunked(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info):
    
    # OPTIMIZATION 10: Process in chunks to balance memory and speed
    chunk_size = 2  # Process 2 examples simultaneously
    all_results = []
    
    for chunk_start in range(0, len(idxs), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(idxs))
        chunk_idxs = idxs[chunk_start:chunk_end]
        
        # Extract activations for chunk
        chunk_wo_activations, chunk_w_activations, chunk_wo_tokenized, chunk_w_tokenized = \
            get_batched_activations_optimized(
                model, tokenizer, 
                prompts_without_context[chunk_start:chunk_end],
                prompts_with_context[chunk_start:chunk_end],
                answers[chunk_start:chunk_end],
                layer_indices, arch_info, device
            )
        
        # Process chunk with shared computation
        chunk_results = process_jas_chunk_parallel(
            chunk_idxs, chunk_wo_activations, chunk_w_activations,
            chunk_wo_tokenized, chunk_w_tokenized, 
            answers[chunk_start:chunk_end], args, model, tokenizer, device, arch_info
        )
        
        all_results.extend(chunk_results)
    
    return all_results
```

---

## **Complete Optimized Implementation**
