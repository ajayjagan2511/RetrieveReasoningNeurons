"""
Optimized Batched Attribution Implementation

Key optimizations:
1. True batching - process all examples in parallel
2. Minimize hook registration/removal overhead
3. Pre-compute activations and reuse
4. Vectorized operations where possible
5. Memory-efficient gradient computation
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


def get_batched_activations(
    model, tokenizer, prompts_wo, prompts_w, answers, 
    layer_indices, arch_info, device
):
    """
    Efficiently extract activations for all layers and all examples in one go.
    This minimizes the number of forward passes.
    """
    batch_size = len(prompts_wo)
    
    # Tokenize all at once
    wo_tokenized = tokenizer(prompts_wo, return_tensors="pt", padding=True, truncation=True).to(device)
    w_tokenized = tokenizer(prompts_w, return_tensors="pt", padding=True, truncation=True).to(device)
    
    # Prepare activation storage
    wo_activations = {}  # {layer_idx: tensor}
    w_activations = {}   # {layer_idx: tensor}
    
    # Register hooks for ALL layers at once
    hooks = []
    activation_storage = {}
    
    def create_hook(layer_idx, storage_key):
        def hook_fn(module, inp, outp):
            activation_storage[storage_key] = inp[0].detach()
        return hook_fn
    
    # Register hooks for all target layers
    for layer_idx in layer_indices:
        mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
        
        wo_hook = mlp_layer.register_forward_hook(
            create_hook(layer_idx, f'wo_{layer_idx}')
        )
        w_hook = mlp_layer.register_forward_hook(
            create_hook(layer_idx, f'w_{layer_idx}')
        )
        hooks.extend([wo_hook, w_hook])
    
    try:
        # Single forward pass for wo_context (all examples)
        with torch.no_grad():
            _ = model(input_ids=wo_tokenized["input_ids"], 
                     attention_mask=wo_tokenized["attention_mask"])
        
        # Extract wo activations
        for layer_idx in layer_indices:
            wo_activations[layer_idx] = activation_storage[f'wo_{layer_idx}'].clone()
        
        # Single forward pass for w_context (all examples)
        with torch.no_grad():
            _ = model(input_ids=w_tokenized["input_ids"], 
                     attention_mask=w_tokenized["attention_mask"])
        
        # Extract w activations
        for layer_idx in layer_indices:
            w_activations[layer_idx] = activation_storage[f'w_{layer_idx}'].clone()
            
    finally:
        # Clean up hooks
        for hook in hooks:
            hook.remove()
    
    return wo_activations, w_activations, wo_tokenized, w_tokenized


def get_batched_token_activations(
    wo_activations, w_activations, wo_tokenized, w_tokenized, 
    answers, tokenizer, arch_info
):
    """
    Extract token-level activations for all examples and layers efficiently.
    """
    batch_size = len(answers)
    batched_data = []
    
    for i in range(batch_size):
        # Process tokenization for this example
        if arch_info["tokenizer_needs_space"]:
            tokens = tokenizer.tokenize(f" {answers[i]}")
        else:
            tokens = tokenizer.tokenize(answers[i])
        gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
        
        w_input_ids = w_tokenized["input_ids"][i]
        gen_start_w = w_input_ids.shape[0] - len(gold_label_ids)
        
        if gen_start_w < 0:
            continue
            
        actual_gold_label_ids = w_input_ids[gen_start_w:].tolist()
        gold_label_ids = actual_gold_label_ids
        
        # Extract activations for this example across all layers
        example_data = {
            'idx': i,
            'gold_label_ids': gold_label_ids,
            'gen_start_w': gen_start_w,
            'w_input_ids': w_tokenized["input_ids"][i:i+1],
            'w_attention_mask': w_tokenized["attention_mask"][i:i+1],
            'layer_activations': {}
        }
        
        for layer_idx in wo_activations.keys():
            wo_seq = wo_activations[layer_idx][i]
            w_seq = w_activations[layer_idx][i]
            
            gen_start_wo = wo_seq.shape[0] - len(gold_label_ids)
            
            # Average over answer token positions
            wo_avg = wo_seq[gen_start_wo:gen_start_wo+len(gold_label_ids)].mean(dim=0).unsqueeze(0)
            w_avg = w_seq[gen_start_w:gen_start_w+len(gold_label_ids)].mean(dim=0).unsqueeze(0)
            
            example_data['layer_activations'][layer_idx] = {
                'wo': wo_avg,
                'w': w_avg
            }
        
        batched_data.append(example_data)
    
    return batched_data


def optimized_batch_as_attribution(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info
):
    """
    Optimized AS attribution with true batching.
    """
    batch_size = len(idxs)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    layer_indices = list(range(layer_start, layer_end))
    
    # Step 1: Get all activations in minimal forward passes
    wo_activations, w_activations, wo_tokenized, w_tokenized = get_batched_activations(
        model, tokenizer, prompts_without_context, prompts_with_context, 
        answers, layer_indices, arch_info, device
    )
    
    # Step 2: Extract token-level activations efficiently  
    batched_data = get_batched_token_activations(
        wo_activations, w_activations, wo_tokenized, w_tokenized,
        answers, tokenizer, arch_info
    )
    
    results = [
        {
            'idx': idxs[i],
            'wo_all_ffn_activations': [],
            'w_all_ffn_activations': [],
            'all_attr_gold': [],
        }
        for i in range(batch_size)
    ]
    
    # Step 3: Vectorized attribution computation per layer
    for layer_idx in layer_indices:
        layer_results = compute_layer_attributions_vectorized(
            batched_data, layer_idx, args, model, tokenizer, device, arch_info
        )
        
        for i, result in enumerate(layer_results):
            if i < len(results):
                results[i]['all_attr_gold'].append(result)
    
    return results


def compute_layer_attributions_vectorized(
    batched_data, layer_idx, args, model, tokenizer, device, arch_info
):
    """
    Compute attributions for a single layer across all examples with vectorization.
    """
    valid_examples = [ex for ex in batched_data if layer_idx in ex['layer_activations']]
    if not valid_examples:
        return []
    
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    layer_results = []
    
    # Process examples with similar token counts together for better batching
    grouped_examples = group_by_token_count(valid_examples)
    
    for token_count, examples in grouped_examples.items():
        if not examples:
            continue
            
        # Vectorized computation for this group
        group_results = compute_group_attributions(
            examples, layer_idx, args, model, mlp_layer, tokenizer, device
        )
        layer_results.extend(group_results)
    
    # Reorder results to match original order
    result_map = {ex['idx']: result for ex, result in zip(valid_examples, layer_results)}
    ordered_results = [result_map.get(ex['idx'], torch.zeros(1)) for ex in batched_data]
    
    return ordered_results


def group_by_token_count(examples):
    """Group examples by number of gold tokens for better batching."""
    groups = {}
    for ex in examples:
        token_count = len(ex['gold_label_ids'])
        if token_count not in groups:
            groups[token_count] = []
        groups[token_count].append(ex)
    return groups


def compute_group_attributions(
    examples, layer_idx, args, model, mlp_layer, tokenizer, device
):
    """
    Compute attributions for a group of examples with the same token count.
    This enables true vectorization.
    """
    if not examples:
        return []
    
    group_size = len(examples)
    token_count = len(examples[0]['gold_label_ids'])
    
    # Stack all wo/w activations for this group
    wo_activations = torch.stack([
        ex['layer_activations'][layer_idx]['wo'] for ex in examples
    ], dim=0)  # (group_size, 1, hidden_dim)
    
    w_activations = torch.stack([
        ex['layer_activations'][layer_idx]['w'] for ex in examples  
    ], dim=0)   # (group_size, 1, hidden_dim)
    
    wo_activations = wo_activations.squeeze(1)  # (group_size, hidden_dim)
    w_activations = w_activations.squeeze(1)    # (group_size, hidden_dim)
    
    # Create scaled inputs for the entire group
    total_steps = args.steps * group_size
    step_size = (w_activations - wo_activations) / args.steps  # (group_size, hidden_dim)
    
    # Create all integration points at once
    all_scaled_activations = []
    for step in range(args.steps):
        step_activations = wo_activations + step_size * step
        all_scaled_activations.append(step_activations)
    
    all_scaled_activations = torch.stack(all_scaled_activations, dim=1)  # (group_size, steps, hidden_dim)
    all_scaled_activations = all_scaled_activations.view(-1, all_scaled_activations.shape[-1])  # (group_size*steps, hidden_dim)
    all_scaled_activations.requires_grad_(True)
    
    # Prepare batched inputs
    all_input_ids = []
    all_attention_masks = []
    all_gold_positions = []
    
    for ex in examples:
        for step in range(args.steps):
            all_input_ids.append(ex['w_input_ids'])
            all_attention_masks.append(ex['w_attention_mask'])
            # Store positions for each gold token
            positions = []
            for token_idx in range(len(ex['gold_label_ids'])):
                pos_idx = ex['gen_start_w'] + token_idx - 1
                positions.append((pos_idx, ex['gold_label_ids'][token_idx]))
            all_gold_positions.append(positions)
    
    # Stack inputs
    batched_input_ids = torch.cat(all_input_ids, dim=0)
    batched_attention_masks = torch.cat(all_attention_masks, dim=0) 
    
    # Single hook for all computations
    total_loss = 0
    
    def injection_hook(module, inp):
        inp0 = inp[0].clone()
        batch_idx = 0
        for ex_idx, ex in enumerate(examples):
            for step in range(args.steps):
                example_batch_idx = ex_idx * args.steps + step
                if example_batch_idx < inp0.shape[0]:
                    # Inject scaled activations for this example at answer token positions
                    for token_idx in range(len(ex['gold_label_ids'])):
                        pos_idx = ex['gen_start_w'] + token_idx
                        if pos_idx < inp0.shape[1]:
                            inp0[example_batch_idx, pos_idx, :] = all_scaled_activations[example_batch_idx]
                batch_idx += 1
        return (inp0,)
    
    hook = mlp_layer.register_forward_pre_hook(injection_hook)
    
    try:
        # Single forward pass for all examples and steps
        outputs = model(input_ids=batched_input_ids, attention_mask=batched_attention_masks)
        
        # Compute loss for all examples and tokens
        batch_idx = 0
        for ex_idx, ex in enumerate(examples):
            for step in range(args.steps):
                if batch_idx >= outputs.logits.shape[0]:
                    break
                    
                for token_idx, token_id in enumerate(ex['gold_label_ids']):
                    pos_idx = ex['gen_start_w'] + token_idx - 1
                    if pos_idx >= 0 and pos_idx < outputs.logits.shape[1]:
                        logits = outputs.logits[batch_idx, pos_idx, :]
                        probs = F.softmax(logits, dim=-1)
                        total_loss += probs[token_id]
                batch_idx += 1
        
        # Compute gradients once for all
        if total_loss > 0:
            gradients = torch.autograd.grad(total_loss, all_scaled_activations, retain_graph=True)[0]
        else:
            gradients = torch.zeros_like(all_scaled_activations)
            
    finally:
        hook.remove()
    
    # Reshape and process gradients
    gradients = gradients.view(group_size, args.steps, -1)  # (group_size, steps, hidden_dim)
    step_sizes = step_size  # (group_size, hidden_dim)
    
    # Compute final attributions
    attributions = []
    for ex_idx in range(group_size):
        ex_grads = gradients[ex_idx]  # (steps, hidden_dim)
        ex_step = step_sizes[ex_idx]  # (hidden_dim)
        
        # Integrate
        attribution = ex_grads.sum(dim=0) * ex_step  # (hidden_dim)
        
        if args.clamp_negatives:
            attribution = torch.clamp(attribution, min=0.0)
            
        attributions.append(attribution.tolist())
    
    return attributions


def optimized_batch_jas_attribution(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info
):
    """
    Optimized JAS attribution - still needs per-example processing due to path dependency,
    but with minimized overhead.
    """
    batch_size = len(idxs)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    layer_indices = list(range(layer_start, layer_end))
    
    # Pre-extract all activations to minimize forward passes
    wo_activations, w_activations, wo_tokenized, w_tokenized = get_batched_activations(
        model, tokenizer, prompts_without_context, prompts_with_context, 
        answers, layer_indices, arch_info, device
    )
    
    batched_data = get_batched_token_activations(
        wo_activations, w_activations, wo_tokenized, w_tokenized,
        answers, tokenizer, arch_info
    )
    
    results = []
    
    # JAS still requires per-example processing due to path dependencies
    # But we can optimize each example's computation
    for ex_data in batched_data:
        if not ex_data['layer_activations']:
            continue
            
        example_result = compute_jas_path_optimized(
            ex_data, layer_indices, args, model, tokenizer, device, arch_info
        )
        results.append(example_result)
    
    return results


def compute_jas_path_optimized(
    ex_data, layer_indices, args, model, tokenizer, device, arch_info
):
    """
    Optimized JAS computation for a single example.
    Minimizes hook registration overhead.
    """
    analysis_path = []
    layer_start = layer_indices[0]
    
    # Pre-compute all scaled inputs to avoid recomputation
    layer_scaled_inputs = {}
    for layer_idx in layer_indices:
        wo_activ = ex_data['layer_activations'][layer_idx]['wo']  
        w_activ = ex_data['layer_activations'][layer_idx]['w']
        scaled_weights, weights_step = scaled_input(wo_activ, w_activ, args.steps, 1)
        scaled_weights.requires_grad_(True)
        layer_scaled_inputs[layer_idx] = (scaled_weights, weights_step)
    
    # Progressive path building with optimized gradient computation
    for current_layer_idx in layer_indices:
        scaled_weights, weights_step = layer_scaled_inputs[current_layer_idx]
        
        # Batch process all integration steps for this layer
        layer_attribution = compute_layer_jas_attribution_batch(
            ex_data, current_layer_idx, analysis_path, layer_scaled_inputs,
            args, model, device, arch_info
        )
        
        # Select best neuron
        if layer_attribution.sum() != 0:
            selected_neuron = torch.argmax(layer_attribution).item()
        else:
            # Fallback
            wo_activ = ex_data['layer_activations'][current_layer_idx]['wo']
            w_activ = ex_data['layer_activations'][current_layer_idx]['w']
            activation_diff = (w_activ - wo_activ).abs()
            selected_neuron = torch.argmax(activation_diff).item()
        
        analysis_path.append([selected_neuron])
    
    # Format results
    jas_triplet = []
    for layer_idx, neuron_list in enumerate(analysis_path):
        actual_layer_idx = layer_start + layer_idx
        for neuron_idx in neuron_list:
            jas_triplet.append([actual_layer_idx, neuron_idx, 1.0])
    
    return {
        'idx': ex_data['idx'],
        'jas_path': jas_triplet,
        'all_attr_gold': jas_triplet,
        'jas_score': len(jas_triplet)
    }


def compute_layer_jas_attribution_batch(
    ex_data, current_layer_idx, analysis_path, layer_scaled_inputs,
    args, model, device, arch_info
):
    """
    Compute JAS attribution for current layer with batched integration steps.
    """
    current_scaled_weights, current_weights_step = layer_scaled_inputs[current_layer_idx]
    layer_grad_accum = torch.zeros_like(current_scaled_weights[0])
    
    # Batch integration steps to reduce hook overhead
    batch_size_inference = args.batch_size_per_inference
    
    for j in range(0, args.steps, batch_size_inference):
        batch_activations = current_scaled_weights[j:j + batch_size_inference]
        if batch_activations.shape[0] == 0:
            continue
        
        batch_activations.requires_grad_(True)
        
        # Create batched inputs
        batched_input_ids = ex_data['w_input_ids'].repeat(batch_activations.shape[0], 1)
        batched_attention_masks = ex_data['w_attention_mask'].repeat(batch_activations.shape[0], 1)
        
        # Single hook registration for this batch
        grads = compute_jas_gradients_single_hook(
            ex_data, current_layer_idx, analysis_path, batch_activations,
            batched_input_ids, batched_attention_masks, layer_scaled_inputs,
            j, args, model, device, arch_info
        )
        
        if grads is not None:
            layer_grad_accum += grads.sum(dim=0)
    
    final_attribution = layer_grad_accum * current_weights_step[0]
    return final_attribution


def compute_jas_gradients_single_hook(
    ex_data, current_layer_idx, analysis_path, batch_activations,
    batched_input_ids, batched_attention_masks, layer_scaled_inputs,
    step_offset, args, model, device, arch_info
):
    """
    Compute gradients with a single hook registration to minimize overhead.
    """
    hooks = []
    
    try:
        # Hook for previous layers in path
        for path_layer_idx, selected_neurons in enumerate(analysis_path):
            actual_layer_idx = current_layer_idx - len(analysis_path) + path_layer_idx
            if actual_layer_idx in layer_scaled_inputs:
                path_scaled_weights, _ = layer_scaled_inputs[actual_layer_idx]
                selected_neuron = selected_neurons[0]
                
                def create_path_hook(layer_weights, neuron_idx, step_off):
                    def path_hook_fn(module, inp):
                        inp0 = inp[0].clone()
                        batch_weights = layer_weights[step_off:step_off + batch_activations.shape[0]]
                        if batch_weights.shape[0] > 0:
                            for token_idx in range(len(ex_data['gold_label_ids'])):
                                pos_idx = ex_data['gen_start_w'] + token_idx
                                if pos_idx < inp0.shape[1]:
                                    inp0[:batch_weights.shape[0], pos_idx, neuron_idx] = batch_weights[:, neuron_idx]
                        return (inp0,)
                    return path_hook_fn
                
                path_mlp_layer = get_mlp_layer(model, arch_info, actual_layer_idx)
                hook = path_mlp_layer.register_forward_pre_hook(
                    create_path_hook(path_scaled_weights, selected_neuron, step_offset)
                )
                hooks.append(hook)
        
        # Hook for current layer
        def current_layer_hook_fn(module, inp):
            inp0 = inp[0].clone()
            for token_idx in range(len(ex_data['gold_label_ids'])):
                pos_idx = ex_data['gen_start_w'] + token_idx
                if pos_idx < inp0.shape[1]:
                    inp0[:batch_activations.shape[0], pos_idx, :] = batch_activations
            return (inp0,)
        
        current_mlp_layer = get_mlp_layer(model, arch_info, current_layer_idx)
        current_hook = current_mlp_layer.register_forward_pre_hook(current_layer_hook_fn)
        hooks.append(current_hook)
        
        # Forward pass
        outputs = model(input_ids=batched_input_ids, attention_mask=batched_attention_masks)
        
        # Compute loss
        total_loss = 0
        for token_idx, token_id in enumerate(ex_data['gold_label_ids']):
            pos_idx = ex_data['gen_start_w'] + token_idx - 1
            if pos_idx >= 0 and pos_idx < outputs.logits.shape[1]:
                logits = outputs.logits[:, pos_idx, :]
                probs = F.softmax(logits, dim=-1)
                total_loss += probs[:, token_id].mean()
        
        # Compute gradients
        if total_loss > 0:
            grads = torch.autograd.grad(total_loss, batch_activations, retain_graph=True)[0]
            return grads
        else:
            return None
            
    except Exception as e:
        logger.warning(f"Error in JAS gradient computation: {e}")
        return None
    finally:
        for hook in hooks:
            hook.remove()


# Helper functions (assuming these exist in the original file)
def scaled_input(minimum_activations, maximum_activations, batch_size, num_batch):
    """Same as original implementation."""
    num_points = batch_size * num_batch
    step = (maximum_activations - minimum_activations) / num_points
    res = torch.cat([torch.add(minimum_activations, step * i) for i in range(num_points)], dim=0)
    if isinstance(step, torch.Tensor):
        return res, step[0]
    else:
        return res, step


def get_mlp_layer(model, arch_info, layer_idx):
    """Same as original implementation - placeholder."""
    # This should be imported from the main file
    pass


def get_num_hidden_layers(model, arch_info):
    """Same as original implementation - placeholder."""
    # This should be imported from the main file
    pass
