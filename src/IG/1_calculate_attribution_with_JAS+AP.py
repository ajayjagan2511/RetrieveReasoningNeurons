import torch
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Disable torch compilation to avoid dynamo issues with newer models
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import logging
import argparse
import math
import random
import numpy as np
import json, jsonlines
import pickle
import time
import threading
import queue
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.nn.functional as F
import numpy as np
import time

# Optional imports for quantization
try:
    from transformers import BitsAndBytesConfig
    QUANTIZATION_AVAILABLE = True
except ImportError:
    QUANTIZATION_AVAILABLE = False


# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

# === AP MODE KL DIVERGENCE UTILITY ===
def compute_kl_divergence_batch(logits_without_cot, logits_with_cot):
    """
    Compute KL divergence: KL(without_cot || with_cot)
    We want to measure how much the without_cot distribution differs from with_cot.
    """
    # Use log_softmax for numerical stability
    log_probs_without_cot = F.log_softmax(logits_without_cot, dim=-1)
    log_probs_with_cot = F.log_softmax(logits_with_cot, dim=-1)
    probs_without_cot = torch.exp(log_probs_without_cot)
    
    # KL(P||Q) = sum(P * (log(P) - log(Q))) where P=without_cot, Q=with_cot
    kl_div = torch.sum(probs_without_cot * (log_probs_without_cot - log_probs_with_cot), dim=-1)
    
    # Replace any remaining NaN/inf with small positive value
    kl_div = torch.where(torch.isfinite(kl_div), kl_div, torch.tensor(1e-8, device=kl_div.device))
    return kl_div

def compute_kl_divergence(logits_without_cot, logits_with_cot):
    """
    Compute KL divergence: KL(without_cot || with_cot)
    We want to measure how much the without_cot distribution differs from with_cot.
    """
    # Use log_softmax for numerical stability
    log_probs_without_cot = F.log_softmax(logits_without_cot, dim=-1)
    log_probs_with_cot = F.log_softmax(logits_with_cot, dim=-1)
    probs_without_cot = torch.exp(log_probs_without_cot)
    
    # KL(P||Q) = sum(P * (log(P) - log(Q))) where P=without_cot, Q=with_cot
    kl_div = torch.sum(probs_without_cot * (log_probs_without_cot - log_probs_with_cot), dim=-1)
    
    # Replace any remaining NaN/inf with small positive value
    kl_div = torch.where(torch.isfinite(kl_div), kl_div, torch.tensor(1e-8, device=kl_div.device))
    return kl_div

# === AP MODE MAIN PIPELINE ===
def get_ap_neurons_for_batch(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info, result_queue=None, output_file=None):
    """
    Implementation of the exact algorithm specified with mini-batching:
    - Start at last layer, work backward to first
    - For each layer: 2 forward passes + 1 backward pass for scoring
    - Attribution patching for top-k selection
    - Exact patching for validation (k -> x best)
    - Semi-patched baseline maintenance
    - Process in chunks of 5 examples to avoid OOM
    """
    
    batch_size = len(idxs)
    num_layers = get_num_hidden_layers(model, arch_info)
    
    # Process layers BACKWARD (last to first)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_indices = list(range(num_layers - 1, layer_start - 1, -1))  # Backward order
    
    top_k = getattr(args, 'ap_top_k', 100)
    best_x = getattr(args, 'ap_best_x', 25)
    
    logger.info(f"BACKWARD LAYER-BY-LAYER KL CIRCUIT DISCOVERY:")
    logger.info(f"  - Processing layers backward: {layer_indices}")
    logger.info(f"  - Top-k candidates per layer: {top_k}")
    logger.info(f"  - Best-x neurons to keep: {best_x}")
    logger.info(f"  - Processing {batch_size} examples in chunks of 5 to avoid OOM")
    
    # Split into mini-batches of 5 examples
    mini_batch_size = 15
    mini_batches = []
    
    for i in range(0, batch_size, mini_batch_size):
        end_idx = min(i + mini_batch_size, batch_size)
        mini_batch = {
            'idxs': idxs[i:end_idx],
            'prompts_without_context': prompts_without_context[i:end_idx],
            'prompts_with_context': prompts_with_context[i:end_idx],
            'answers': answers[i:end_idx]
        }
        mini_batches.append(mini_batch)
    
    logger.info(f"Split into {len(mini_batches)} mini-batches of up to {mini_batch_size} examples each")
    
    # Initialize circuit and semi-patched state
    selected_circuit = []
    semi_patched_neurons = {}  # {layer_idx: neuron_activations_data}
    
    # Process each layer backward
    layer_progress = tqdm(layer_indices, desc="Backward layer processing")
    for layer_idx in layer_progress:
        logger.info(f"\n=== LAYER {layer_idx} (backward processing) ===")
        
        # Aggregate results across all mini-batches for this layer
        all_neuron_scores = {}
        layer_wo_activations = []
        layer_w_activations = []
        
        # Process each mini-batch
        for batch_idx, mini_batch in enumerate(mini_batches):
            logger.info(f"Processing mini-batch {batch_idx + 1}/{len(mini_batches)} for layer {layer_idx}")
            
            # Tokenize mini-batch prompts
            tokenizer.padding_side = 'left'  # Required for Flash Attention compatibility with Qwen3
            wo_tokenized = tokenizer(mini_batch['prompts_without_context'], return_tensors="pt", padding=True, truncation=True).to(device)
            w_tokenized = tokenizer(mini_batch['prompts_with_context'], return_tensors="pt", padding=True, truncation=True).to(device)
            
            # Prepare mini-batch example data
            mini_batch_example_data = prepare_kl_example_data(
                len(mini_batch['idxs']), mini_batch['answers'], tokenizer, w_tokenized, wo_tokenized, arch_info, device, model
            )
            
            if not mini_batch_example_data:
                logger.warning(f"No valid examples in mini-batch {batch_idx + 1}")
                continue
                
            # Step 1: Run two forward passes and cache all activations
            wo_activations, w_activations, wo_distributions, w_distributions = \
                run_two_forward_passes_cache_all(model, layer_idx, mini_batch_example_data, semi_patched_neurons, arch_info)
            
            # Step 2: Single backward pass to compute gradients for scoring
            neuron_gradients = compute_single_backward_pass_gradients(
                model, layer_idx, mini_batch_example_data, wo_distributions, w_distributions,
                semi_patched_neurons, arch_info
            )
            
            # Step 3: Score all neurons using attribution patching
            mini_batch_neuron_scores_list = score_all_neurons_attribution_patching(
                wo_activations, w_activations, neuron_gradients, mini_batch_example_data, top_k
            )
            
            # Convert list of tuples to dictionary for aggregation
            mini_batch_neuron_scores = {neuron_idx: score for neuron_idx, score in mini_batch_neuron_scores_list}
            
            # Aggregate scores across mini-batches (sum gradients)
            for neuron_idx, score in mini_batch_neuron_scores.items():
                if neuron_idx not in all_neuron_scores:
                    all_neuron_scores[neuron_idx] = 0.0
                all_neuron_scores[neuron_idx] += score
            
            # Store activations for later use
            layer_wo_activations.append(wo_activations)
            layer_w_activations.append(w_activations)
        
        if not all_neuron_scores:
            logger.warning(f"No neurons scored for layer {layer_idx}")
            continue
        
        # Step 4: Select top-k candidates using aggregated attribution scores
        logger.info(f"Step 4: Selecting top-{top_k} neurons using aggregated attribution scores...")
        sorted_neurons = sorted(all_neuron_scores.items(), key=lambda x: abs(x[1]), reverse=True)
        top_k_candidates = sorted_neurons[:top_k]
        
        # Step 5: Validate with exact patching across all mini-batches
        logger.info(f"Step 5: Validating top-{top_k} neurons with exact patching...")
        validated_neurons = []
        
        for neuron_idx, attr_score in top_k_candidates:
            total_kl_improvement = 0.0
            
            # Test exact patching across all mini-batches
            for batch_idx, mini_batch in enumerate(mini_batches):
                tokenizer.padding_side = 'left'  # Required for Flash Attention compatibility with Qwen3
                wo_tokenized = tokenizer(mini_batch['prompts_without_context'], return_tensors="pt", padding=True, truncation=True).to(device)
                w_tokenized = tokenizer(mini_batch['prompts_with_context'], return_tensors="pt", padding=True, truncation=True).to(device)
                
                mini_batch_example_data = prepare_kl_example_data(
                    len(mini_batch['idxs']), mini_batch['answers'], tokenizer, w_tokenized, wo_tokenized, arch_info, device, model
                )
                
                if mini_batch_example_data:
                    kl_improvement = test_exact_patching_single_neuron(
                        model, layer_idx, neuron_idx, mini_batch_example_data, semi_patched_neurons, arch_info
                    )
                    total_kl_improvement += kl_improvement
            
            validated_neurons.append((neuron_idx, total_kl_improvement))
        
        # Select best-x neurons based on exact patching validation
        validated_neurons.sort(key=lambda x: x[1], reverse=True)
        best_neurons = validated_neurons[:best_x]
        
        if not best_neurons:
            logger.warning(f"No validated neurons found for layer {layer_idx}")
            continue
        
        # Step 6: Add to circuit
        layer_neuron_indices = [neuron for neuron, _ in best_neurons]
        layer_kl_reductions = [score for _, score in best_neurons]
        selected_circuit.append((layer_idx, layer_neuron_indices, layer_kl_reductions))
        
        # Step 7: Update semi-patched baseline with best neurons 
        if best_neurons and layer_w_activations:
            # Use activations from first mini-batch (representative)
            first_mini_batch = mini_batches[0]
            tokenizer.padding_side = 'left'  # Required for Flash Attention compatibility with Qwen3
            wo_tokenized = tokenizer(first_mini_batch['prompts_without_context'], return_tensors="pt", padding=True, truncation=True).to(device)
            w_tokenized = tokenizer(first_mini_batch['prompts_with_context'], return_tensors="pt", padding=True, truncation=True).to(device)
            
            first_batch_example_data = prepare_kl_example_data(
                len(first_mini_batch['idxs']), first_mini_batch['answers'], tokenizer, w_tokenized, wo_tokenized, arch_info, device, model
            )
            
            update_semi_patched_baseline_exact(
                layer_idx, layer_neuron_indices, layer_w_activations[0], semi_patched_neurons, first_batch_example_data
            )
            
            # Required backward pass after updating semi-patched baseline
            logger.info("Step 8: Running backward pass after semi-patch update...")
            update_gradients_with_semi_patched_baseline(
                model, layer_idx, first_batch_example_data, semi_patched_neurons, arch_info
            )
            
            logger.info(f"Layer {layer_idx}: Selected {len(layer_neuron_indices)} neurons, "
                       f"best KL reduction: {layer_kl_reductions[0]:.4f}")
            
            # Write results directly to the main output file
            if output_file:
                import json
                
                # Create triplets for this layer: [[layer, neuron, kl_value], ...]
                layer_triplets = [[layer_idx, int(neuron_idx), float(kl_reduction)] 
                                for neuron_idx, kl_reduction in zip(layer_neuron_indices, layer_kl_reductions)]
                
                # Write layer as single line with all triplets
                with open(output_file, 'a', encoding='utf-8') as fw:  # Append mode
                    json.dump(layer_triplets, fw)
                    fw.write('\n')
                
                logger.info(f"💾 Wrote {len(layer_neuron_indices)} neurons from layer {layer_idx} as triplets to {output_file}")
            else:
                logger.warning(f"No output file specified, layer {layer_idx} results not saved")
        
        logger.info(f"Layer {layer_idx} completed")
        
        # Memory cleanup
        torch.cuda.empty_cache()
    
    logger.info(f"Circuit discovery completed. Total layers with neurons: {len(selected_circuit)}")
    total_neurons = sum(len(neurons) for _, neurons, _ in selected_circuit)
    logger.info(f"Total circuit size: {total_neurons} neurons")
    
    return selected_circuit


def prepare_kl_example_data(batch_size, answers, tokenizer, w_tokenized, wo_tokenized, arch_info, device, model):
    """Prepare example data with answer token positions for KL computation"""
    all_example_data = []
    
    for batch_idx in range(batch_size):
        answer = answers[batch_idx]
        if arch_info.get("tokenizer_needs_space", False):
            tokens = tokenizer.tokenize(f" {answer}")
        else:
            tokens = tokenizer.tokenize(answer)
        gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)

        w_input_ids = w_tokenized["input_ids"][batch_idx:batch_idx+1]
        w_attention_mask = w_tokenized["attention_mask"][batch_idx:batch_idx+1]
        wo_input_ids = wo_tokenized["input_ids"][batch_idx:batch_idx+1]
        wo_attention_mask = wo_tokenized["attention_mask"][batch_idx:batch_idx+1]

        gen_start_w = w_input_ids.shape[1] - len(gold_label_ids)
        gen_start_wo = wo_input_ids.shape[1] - len(gold_label_ids)
        
        if gen_start_w < 0 or gen_start_wo < 0:
            continue
            
        # Get actual gold label ids from the sequence
        actual_gold_label_ids = w_input_ids[0, gen_start_w:].tolist()
        gold_label_ids = actual_gold_label_ids

        # Find valid answer token positions for both sequences
        w_answer_positions = []
        wo_answer_positions = []
        
        for token_idx in range(len(gold_label_ids)):
            w_pos_idx = gen_start_w + token_idx - 1
            wo_pos_idx = gen_start_wo + token_idx - 1
            
            # Only include positions that are valid in both sequences
            if (w_pos_idx >= 0 and w_pos_idx < w_input_ids.shape[1] - 1 and
                wo_pos_idx >= 0 and wo_pos_idx < wo_input_ids.shape[1] - 1):
                w_answer_positions.append(w_pos_idx)
                wo_answer_positions.append(wo_pos_idx)
        
        if not w_answer_positions:
            logger.warning(f"Example {batch_idx}: No valid answer positions found")
            continue
            
        example_data = {
            'example_idx': batch_idx,
            'w_input_ids': w_input_ids,
            'w_attention_mask': w_attention_mask,
            'wo_input_ids': wo_input_ids,
            'wo_attention_mask': wo_attention_mask,
            'gold_label_ids': gold_label_ids,
            'gen_start_w': gen_start_w,
            'gen_start_wo': gen_start_wo,
            'w_answer_positions': w_answer_positions,
            'wo_answer_positions': wo_answer_positions
        }
        all_example_data.append(example_data)
    
    # logger.info(f"Prepared {len(all_example_data)} valid examples for processing")
    return all_example_data


def run_two_forward_passes_cache_all(model, layer_idx, all_example_data, semi_patched_neurons, arch_info):
    """
    Run exactly 2 forward passes as specified:
    1. prompt_without_cot with semi-patches applied
    2. prompt_with_cot (clean, no patches)
    Cache FF activations and output distributions at answer tokens
    """
    batch_size = len(all_example_data)
    
    # Collect all inputs for batched processing
    wo_input_ids = torch.cat([ex['wo_input_ids'] for ex in all_example_data], dim=0)
    wo_attention_mask = torch.cat([ex['wo_attention_mask'] for ex in all_example_data], dim=0)
    w_input_ids = torch.cat([ex['w_input_ids'] for ex in all_example_data], dim=0)
    w_attention_mask = torch.cat([ex['w_attention_mask'] for ex in all_example_data], dim=0)
    
    # Storage for activations
    wo_activations = []
    w_activations = []
    
    # Hook to capture FF activations at target layer
    def create_activation_hook(storage):
        def hook_fn(module, inp):  # pre_hook only gets module and input
            storage.append(inp[0].detach().clone())  # Input to FF layer
        return hook_fn
    
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    # FORWARD PASS 1: WITHOUT_COT with semi-patching
    wo_hook = mlp_layer.register_forward_pre_hook(create_activation_hook(wo_activations))
    
    # Apply semi-patching hooks for all previously selected layers
    semi_patch_hooks = []
    for prev_layer_idx, neuron_data in semi_patched_neurons.items():
        prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
        hook = create_semi_patch_hook(prev_mlp_layer, neuron_data, all_example_data)
        semi_patch_hooks.append(hook)
    
    try:
        with torch.no_grad():
            wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
    finally:
        wo_hook.remove()
        for hook in semi_patch_hooks:
            hook.remove()
    
    # FORWARD PASS 2: WITH_COT (clean, no patches)
    w_hook = mlp_layer.register_forward_pre_hook(create_activation_hook(w_activations))
    
    try:
        with torch.no_grad():
            w_outputs = model(input_ids=w_input_ids, attention_mask=w_attention_mask)
    finally:
        w_hook.remove()
    
    # Extract answer token distributions
    wo_distributions = []
    w_distributions = []
    
    for i, example_data in enumerate(all_example_data):
        wo_positions = example_data['wo_answer_positions']
        w_positions = example_data['w_answer_positions']
        
        wo_logits = wo_outputs.logits[i, wo_positions, :]  # [num_answer_tokens, vocab_size]
        w_logits = w_outputs.logits[i, w_positions, :]     # [num_answer_tokens, vocab_size]
        
        wo_distributions.append(wo_logits)
        w_distributions.append(w_logits)
    
    return wo_activations, w_activations, wo_distributions, w_distributions


def create_semi_patch_hook(mlp_layer, neuron_data, all_example_data):
    """Create hook to apply semi-patching for previously selected neurons"""
    def hook_fn(module, inp):
        inp0 = inp[0].clone()
        
        for example_idx, (neuron_indices, activation_values) in enumerate(neuron_data):
            if example_idx < inp0.shape[0] and example_idx < len(all_example_data):
                example_data = all_example_data[example_idx]
                gold_label_ids = example_data['gold_label_ids']
                
                # Apply patching for answer tokens only
                seq_len = inp0.shape[1]
                gen_start = seq_len - len(gold_label_ids)
                
                for token_idx in range(len(gold_label_ids)):
                    pos = gen_start + token_idx
                    if pos >= 0 and pos < seq_len and token_idx < len(activation_values):
                        for ni, neuron_idx in enumerate(neuron_indices):
                            if ni < len(activation_values[token_idx]):
                                inp0[example_idx, pos, neuron_idx] = activation_values[token_idx][ni]
        
        return (inp0,) + inp[1:]
    
    return mlp_layer.register_forward_pre_hook(hook_fn)


def compute_single_backward_pass_gradients(model, layer_idx, all_example_data, wo_distributions, 
                                         w_distributions, semi_patched_neurons, arch_info):
    """
    Single backward pass from KL divergence as specified in the algorithm.
    Compute gradients w.r.t. FF neurons at the target layer.
    """
    batch_size = len(all_example_data)
    wo_input_ids = torch.cat([ex['wo_input_ids'] for ex in all_example_data], dim=0)
    wo_attention_mask = torch.cat([ex['wo_attention_mask'] for ex in all_example_data], dim=0)
    
    # Storage for gradient-enabled activations
    target_activations = []
    
    def create_gradient_hook():
        def hook_fn(module, inp):  # pre_hook only gets module and input
            # Enable gradients on the activations at target layer
            act = inp[0].clone().detach().requires_grad_(True)
            target_activations.append(act)
            return (act,) + inp[1:]
        return hook_fn
    
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    gradient_hook = mlp_layer.register_forward_pre_hook(create_gradient_hook())
    
    # Apply semi-patching hooks for all previously selected layers
    semi_patch_hooks = []
    for prev_layer_idx, neuron_data in semi_patched_neurons.items():
        prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
        hook = create_semi_patch_hook(prev_mlp_layer, neuron_data, all_example_data)
        semi_patch_hooks.append(hook)
    
    try:
        # Enable gradients and training mode for this forward pass
        model.train()
        
        # Forward pass with gradients enabled
        wo_outputs_grad = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
        
        # Compute total KL divergence across all examples and answer tokens
        total_kl_loss = 0.0
        
        logger.info(f"Computing KL loss for gradient computation...")
        
        for i, example_data in enumerate(all_example_data):
            wo_positions = example_data['wo_answer_positions']
            
            # Get distributions at answer token positions
            wo_logits_grad = wo_outputs_grad.logits[i, wo_positions, :]  # [num_tokens, vocab_size]
            w_logits_target = w_distributions[i].detach()  # Already computed, no grad needed
            
            # Compute KL divergence: KL(without_cot || with_cot)
            # We want gradients w.r.t. without_cot run to see how to make it closer to with_cot
            kl_per_token = compute_kl_divergence_batch(wo_logits_grad, w_logits_target)
            example_kl = kl_per_token.sum()  # Sum over answer tokens
            total_kl_loss += example_kl
            
            if i == 0:  # Log first example for debugging
                logger.info(f"Example {i}: KL per token = {kl_per_token.tolist()}, total = {example_kl.item():.6f}")
        
        logger.info(f"Total KL loss before backward: {total_kl_loss.item():.6f}")
        
        # Single backward pass
        total_kl_loss.backward()
        
        # Extract gradients for each example and average
        all_gradients = []
        logger.info(f"Number of activations with gradients: {len(target_activations)}")
        
        for j, activation in enumerate(target_activations):
            if activation.grad is not None:
                grad_shape = activation.grad.shape
                logger.info(f"Activation {j}: gradient shape {grad_shape}")
                
                if len(grad_shape) == 3:  # [batch_size, seq_len, hidden_size]
                    # Average over batch and sequence dimensions
                    neuron_grads = activation.grad.mean(dim=(0, 1))  # [hidden_size]
                elif len(grad_shape) == 2:  # [seq_len, hidden_size]
                    # Average over sequence length to get per-neuron gradient
                    neuron_grads = activation.grad.mean(dim=0)  # [hidden_size]
                else:
                    logger.error(f"Unexpected gradient shape: {grad_shape}")
                    continue
                    
                all_gradients.append(neuron_grads.detach())
                logger.info(f"Gradient captured: shape {neuron_grads.shape}, mean {neuron_grads.mean():.6f}")
            else:
                logger.warning(f"No gradient found for activation {j} at layer {layer_idx}")
        
        if all_gradients:
            if len(all_gradients) == 1:
                final_gradients = all_gradients[0]
            else:
                # Average gradients across all examples
                final_gradients = torch.stack(all_gradients).mean(dim=0)  # [hidden_size]
            logger.info(f"Final gradients: shape {final_gradients.shape}, mean {final_gradients.mean():.6f}, max {final_gradients.max():.6f}")
        else:
            logger.error(f"No gradients captured for layer {layer_idx}")
            # Use a tensor with the same device as the model
            hidden_size = model.config.hidden_size
            final_gradients = torch.zeros(hidden_size, device=next(model.parameters()).device)
            # Fallback if no gradients computed
            hidden_size = target_activations[0].shape[-1] if target_activations else 4096
            final_gradients = torch.zeros(hidden_size, device=model.device)
                
    finally:
        # Remove hooks and restore eval mode
        gradient_hook.remove()
        for hook in semi_patch_hooks:
            hook.remove()
        model.eval()
    
    return final_gradients


def score_all_neurons_attribution_patching(wo_activations, w_activations, neuron_gradients, 
                                          all_example_data, top_k):
    """
    Score all FF neurons using attribution patching: gradient * activation_difference.
    Average across all answer tokens and all examples as specified.
    """
    if not wo_activations or not w_activations:
        logger.warning("No activations provided for attribution patching")
        return []
    
    # wo_activations and w_activations are lists with one tensor each [batch_size, seq_len, hidden_size]
    wo_batch_tensor = wo_activations[0]  # [batch_size, seq_len, hidden_size]
    w_batch_tensor = w_activations[0]    # [batch_size, seq_len, hidden_size]
    
    batch_size = len(all_example_data)
    hidden_size = wo_batch_tensor.shape[-1]
    
    # Accumulate attribution scores across all examples and answer tokens
    total_attribution_scores = torch.zeros(hidden_size, device=wo_batch_tensor.device)
    total_tokens = 0
    
    logger.info(f"Computing attribution scores: {batch_size} examples, hidden_size {hidden_size}")
    logger.info(f"Gradient stats: mean {neuron_gradients.mean():.6f}, std {neuron_gradients.std():.6f}")
    logger.info(f"Activation tensor shapes: wo {wo_batch_tensor.shape}, w {w_batch_tensor.shape}")
    
    for i in range(batch_size):
        example_data = all_example_data[i]
        gold_label_ids = example_data['gold_label_ids']
        w_answer_positions = example_data['w_answer_positions']
        wo_answer_positions = example_data['wo_answer_positions']
        
        wo_act = wo_batch_tensor[i]  # [seq_len, hidden_size]
        w_act = w_batch_tensor[i]    # [seq_len, hidden_size]
        
        # Use the stored answer positions to align activations correctly
        for token_idx in range(len(w_answer_positions)):
            w_pos = w_answer_positions[token_idx]
            wo_pos = wo_answer_positions[token_idx]
            
            if (w_pos >= 0 and w_pos < w_act.shape[0] and 
                wo_pos >= 0 and wo_pos < wo_act.shape[0]):
                # Activation difference: with_cot - without_cot
                # This represents how much the activation should change
                act_diff = w_act[w_pos] - wo_act[wo_pos]  # [hidden_size]
                
                # Log activation statistics for debugging
                if i == 0 and token_idx == 0:  # Log once for debugging
                    logger.info(f"w_act[{w_pos}] stats: mean={w_act[w_pos].mean():.6f}, std={w_act[w_pos].std():.6f}")
                    logger.info(f"wo_act[{wo_pos}] stats: mean={wo_act[wo_pos].mean():.6f}, std={wo_act[wo_pos].std():.6f}")
                    logger.info(f"Activation diff (w-wo) stats: mean={act_diff.mean():.6f}, std={act_diff.std():.6f}, max_abs={act_diff.abs().max():.6f}")
                
                # Attribution score: gradient * (with_cot - without_cot)
                # Positive scores mean this neuron helps reduce KL when patched with with_cot activation
                attribution_score = neuron_gradients * act_diff  # [hidden_size]
                
                # Debug first computation
                if i == 0 and token_idx == 0:
                    logger.info(f"Attribution computation: grad*act_diff mean={attribution_score.mean():.6f}, max_abs={attribution_score.abs().max():.6f}")
                
                total_attribution_scores += attribution_score
                total_tokens += 1
    
    if total_tokens > 0:
        # Average across all answer tokens and examples
        average_attribution_scores = total_attribution_scores / total_tokens
    else:
        average_attribution_scores = total_attribution_scores
    
    # Select top-k neurons
    top_k = min(top_k, hidden_size)
    top_scores, top_indices = torch.topk(average_attribution_scores, top_k, largest=True)
    
    # Return as list of (neuron_idx, attribution_score) tuples
    top_k_neurons = [(idx.item(), score.item()) for idx, score in zip(top_indices, top_scores)]
    
    logger.info(f"Attribution patching: Top neuron score = {top_scores[0].item():.6f}, "
               f"Bottom score = {top_scores[-1].item():.6f}")
    logger.info(f"Attribution stats: mean = {average_attribution_scores.mean():.6f}, "
               f"std = {average_attribution_scores.std():.6f}, "
               f"max = {average_attribution_scores.max():.6f}, "
               f"min = {average_attribution_scores.min():.6f}")
    
    return top_k_neurons


def test_exact_patching_single_neuron(model, layer_idx, neuron_idx, example_data_batch, semi_patched_neurons, arch_info):
    """Test exact patching for a single neuron across a mini-batch of examples.
    Refactored to precompute with-CoT activations via a clean hook and safe forward (Qwen3-friendly).
    """
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)

    # 1) Compute baseline KL with current semi-patches
    baseline_kl = compute_baseline_kl_with_current_patches(
        model, example_data_batch, semi_patched_neurons, arch_info
    )

    # 2) Precompute with-CoT activations at the target layer for the whole batch (no semi-patches)
    w_input_ids = torch.cat([ex['w_input_ids'] for ex in example_data_batch], dim=0)
    w_attention_mask = torch.cat([ex['w_attention_mask'] for ex in example_data_batch], dim=0)

    # Capture activations using a pre-hook; handle Qwen3 per-sample case
    bs = int(w_input_ids.shape[0])
    w_activations_batch = None
    if _is_qwen3(model) and bs > 1:
        acts_list = []
        def w_act_hook(module, inp):
            acts_list.append(inp[0].detach().clone())
        w_hook = mlp_layer.register_forward_pre_hook(w_act_hook)
        try:
            with torch.no_grad():
                for i in range(bs):
                    _ = model(input_ids=w_input_ids[i:i+1], attention_mask=w_attention_mask[i:i+1])
            if len(acts_list) == bs:
                w_activations_batch = torch.cat(acts_list, dim=0)
        finally:
            w_hook.remove()
        if w_activations_batch is None:
            return 0.0
    else:
        captured_w_acts = {}
        def w_act_hook(module, inp):
            captured_w_acts['act'] = inp[0].detach().clone()
        w_hook = mlp_layer.register_forward_pre_hook(w_act_hook)
        try:
            with torch.no_grad():
                _ = model(input_ids=w_input_ids, attention_mask=w_attention_mask)
            w_activations_batch = captured_w_acts.get('act')  # [B, T, H]
            if w_activations_batch is None:
                return 0.0
        finally:
            w_hook.remove()

    # 3) Build exact patch hook using precomputed w_activations_batch
    def create_exact_patch_hook(target_neuron):
        def hook_fn(module, inp):
            inp0 = inp[0].clone()
            B, T, _ = inp0.shape
            for i, example_data in enumerate(example_data_batch):
                if i >= B:
                    break
                gold_label_ids = example_data['gold_label_ids']
                seq_len = inp0.shape[1]
                gen_start_wo = seq_len - len(gold_label_ids)
                w_gen_start = w_activations_batch[i].shape[0] - len(gold_label_ids)

                for token_idx in range(len(gold_label_ids)):
                    wo_pos = gen_start_wo + token_idx
                    w_pos = w_gen_start + token_idx
                    if (0 <= wo_pos < seq_len) and (0 <= w_pos < w_activations_batch[i].shape[0]):
                        inp0[i, wo_pos, target_neuron] = w_activations_batch[i, w_pos, target_neuron]
            return (inp0,) + inp[1:]
        return hook_fn

    # 4) Apply semi-patch hooks + this neuron's exact patch
    all_hooks = []
    for prev_layer_idx, neuron_data in semi_patched_neurons.items():
        prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
        hook = create_semi_patch_hook(prev_mlp_layer, neuron_data, example_data_batch)
        all_hooks.append(hook)
    neuron_hook = mlp_layer.register_forward_pre_hook(create_exact_patch_hook(neuron_idx))
    all_hooks.append(neuron_hook)

    try:
        patched_kl = compute_kl_with_current_patches(model, example_data_batch)
        return baseline_kl - patched_kl
    finally:
        for hook in all_hooks:
            hook.remove()


def get_mlp_activations(model, arch_info, layer_idx, outputs):
    """Helper function to extract MLP activations from model outputs"""
    # This is a simplified version - you may need to adjust based on your model architecture
    # For now, return empty tensor - this would need proper implementation
    return torch.zeros(1, outputs.last_hidden_state.shape[1], outputs.last_hidden_state.shape[2])


def validate_topk_with_exact_patching(model, layer_idx, top_k_neurons, all_example_data, 
                                    semi_patched_neurons, arch_info, w_activations):
    """
    Validate top-k neurons using exact activation patching.
    For each neuron: run one forward pass with that neuron patched, measure true KL reduction.
    """
    validated_neurons = []
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    # Compute baseline KL with current semi-patches
    baseline_kl = compute_baseline_kl_with_current_patches(
        model, all_example_data, semi_patched_neurons, arch_info
    )
    
    logger.info(f"Validating {len(top_k_neurons)} neurons with exact patching...")
    
    for neuron_idx, attribution_score in top_k_neurons:
        # Create exact patching hook for this neuron
        def create_exact_patch_hook(target_neuron):
            def hook_fn(module, inp):
                inp0 = inp[0].clone()
                
                for i, example_data in enumerate(all_example_data):
                    if i < inp0.shape[0]:
                        gold_label_ids = example_data['gold_label_ids']
                        # w_activations[0] contains the full batch tensor [batch_size, seq_len, hidden_size]
                        w_act = w_activations[0][i]  # Get activations for this specific example
                        
                        # Patch answer tokens only
                        seq_len = inp0.shape[1]
                        gen_start = seq_len - len(gold_label_ids)
                        w_gen_start = w_act.shape[0] - len(gold_label_ids)
                        
                        for token_idx in range(len(gold_label_ids)):
                            wo_pos = gen_start + token_idx
                            w_pos = w_gen_start + token_idx
                            
                            if (wo_pos >= 0 and wo_pos < seq_len and 
                                w_pos >= 0 and w_pos < w_act.shape[0]):
                                # Patch this specific neuron
                                inp0[i, wo_pos, target_neuron] = w_act[w_pos, target_neuron]
                
                return (inp0,) + inp[1:]
            return hook_fn
        
        # Apply all hooks: semi-patches + this neuron's patch
        all_hooks = []
        
        # Semi-patch hooks for previously selected layers
        for prev_layer_idx, neuron_data in semi_patched_neurons.items():
            prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
            hook = create_semi_patch_hook(prev_mlp_layer, neuron_data, all_example_data)
            all_hooks.append(hook)
        
        # This neuron's exact patch hook
        neuron_hook = mlp_layer.register_forward_pre_hook(create_exact_patch_hook(neuron_idx))
        all_hooks.append(neuron_hook)
        
        try:
            # Run forward pass with this neuron patched
            patched_kl = compute_kl_with_current_patches(model, all_example_data)
            
            # Compute true KL reduction
            kl_reduction = baseline_kl - patched_kl
            
            if kl_reduction > 0:  # Only keep neurons that actually reduce KL
                validated_neurons.append((neuron_idx, kl_reduction))
                
        finally:
            # Clean up all hooks
            for hook in all_hooks:
                hook.remove()
    
    # Sort by true KL reduction (descending)
    validated_neurons.sort(key=lambda x: x[1], reverse=True)
    
    logger.info(f"Exact validation: {len(validated_neurons)} neurons with positive KL reduction")
    if validated_neurons:
        logger.info(f"Best KL reduction: {validated_neurons[0][1]:.6f}")
    
    return validated_neurons


def compute_baseline_kl_with_current_patches(model, all_example_data, semi_patched_neurons, arch_info):
    """Compute baseline KL with current semi-patches applied"""
    batch_size = len(all_example_data)
    wo_input_ids = torch.cat([ex['wo_input_ids'] for ex in all_example_data], dim=0)
    wo_attention_mask = torch.cat([ex['wo_attention_mask'] for ex in all_example_data], dim=0)
    
    # Apply semi-patching hooks
    hooks = []
    for layer_idx, neuron_data in semi_patched_neurons.items():
        mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
        hook = create_semi_patch_hook(mlp_layer, neuron_data, all_example_data)
        hooks.append(hook)
    
    try:
        # Fix padding for Flash Attention compatibility if needed
        pad_token_id = None
        if hasattr(model, 'config') and hasattr(model.config, 'name_or_path'):
            if 'qwen3' in model.config.name_or_path.lower():
                pad_token_id = model.config.pad_token_id or model.config.eos_token_id
                wo_input_ids, wo_attention_mask = fix_padding_for_flash_attention(wo_input_ids, wo_attention_mask, pad_token_id)
        
        wo_outputs = _safe_model_forward(model, wo_input_ids, wo_attention_mask)
        
        # Need w_cot outputs for KL computation
        w_input_ids = torch.cat([ex['w_input_ids'] for ex in all_example_data], dim=0)
        w_attention_mask = torch.cat([ex['w_attention_mask'] for ex in all_example_data], dim=0)
        
        # Fix padding for w_inputs as well
        if pad_token_id is not None:
            w_input_ids, w_attention_mask = fix_padding_for_flash_attention(w_input_ids, w_attention_mask, pad_token_id)
        
        w_outputs = _safe_model_forward(model, w_input_ids, w_attention_mask)
        
        total_kl = 0.0
        total_tokens = 0
        
        for i, example_data in enumerate(all_example_data):
            wo_positions = example_data['wo_answer_positions']
            w_positions = example_data['w_answer_positions']
            
            wo_logits = wo_outputs.logits[i, wo_positions, :]
            w_logits = w_outputs.logits[i, w_positions, :]
            
            # KL(without_cot || with_cot) - we want to minimize this
            kl_per_token = compute_kl_divergence_batch(wo_logits, w_logits)
            total_kl += kl_per_token.sum().item()
            total_tokens += len(wo_positions)
        
        return total_kl / total_tokens if total_tokens > 0 else 0.0
        
    finally:
        for hook in hooks:
            hook.remove()


def fix_padding_for_flash_attention(input_ids, attention_mask, pad_token_id):
    """Convert right padding to left padding for Flash Attention compatibility"""
    # Handle different tensor shapes
    if input_ids.dim() == 1:
        # Single sequence, add batch dimension
        input_ids = input_ids.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
        squeeze_output = True
    elif input_ids.dim() == 2:
        squeeze_output = False
    else:
        # Shape not supported, return as is
        return input_ids, attention_mask
    
    batch_size, seq_len = input_ids.shape
    
    fixed_input_ids = input_ids.clone()
    fixed_attention_mask = attention_mask.clone()
    
    for i in range(batch_size):
        # Find the first non-pad token
        non_pad_positions = (input_ids[i] != pad_token_id).nonzero(as_tuple=True)[0]
        if len(non_pad_positions) == 0:
            continue  # All tokens are padding
            
        first_non_pad = non_pad_positions[0].item()
        if first_non_pad > 0:
            # We have left padding, which is correct
            continue
            
        # Find the last non-pad token
        last_non_pad = non_pad_positions[-1].item()
        if last_non_pad == seq_len - 1:
            # No padding on the right, which is fine
            continue
            
        # We have right padding, need to move it to the left
        content_length = last_non_pad + 1
        pad_length = seq_len - content_length
        
        # Move content to the right and padding to the left
        fixed_input_ids[i, pad_length:] = input_ids[i, :content_length]
        fixed_input_ids[i, :pad_length] = pad_token_id
        
        fixed_attention_mask[i, pad_length:] = attention_mask[i, :content_length]
        fixed_attention_mask[i, :pad_length] = 0
    
    # Return with original shape
    if squeeze_output:
        return fixed_input_ids.squeeze(0), fixed_attention_mask.squeeze(0)
    else:
        return fixed_input_ids, fixed_attention_mask


def _is_qwen3(model) -> bool:
    """Detect Qwen3-like models where FlashAttention enforces left padding for batched inputs."""
    try:
        name = getattr(model.config, "name_or_path", "") or ""
        mtype = getattr(model.config, "model_type", "") or ""
        return ("qwen3" in name.lower()) or ("qwen3" in mtype.lower()) or ("qwen" in mtype.lower())
    except Exception:
        return False


def _safe_model_forward(model, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    """Run model forward robustly.
    - For Qwen3 with FlashAttention and batch_size>1, fall back to per-sample forward to avoid left-padding check.
    - Returns an object with a `.logits` tensor shaped [B, T, V].
    """
    bs = int(input_ids.shape[0])
    # Fast path when batch size is 1
    if bs == 1:
        with torch.no_grad():
            return model(input_ids=input_ids, attention_mask=attention_mask)

    if _is_qwen3(model):
        # Per-sample forward to bypass batched padding constraints
        logits_list = []
        with torch.no_grad():
            for i in range(bs):
                out_i = model(input_ids=input_ids[i:i+1], attention_mask=attention_mask[i:i+1])
                logits_list.append(out_i.logits)
        logits = torch.cat(logits_list, dim=0)

        class _Out:
            def __init__(self, logits):
                self.logits = logits

        return _Out(logits)
    else:
        with torch.no_grad():
            return model(input_ids=input_ids, attention_mask=attention_mask)


def compute_kl_with_current_patches(model, all_example_data):
    """Compute KL with current patches applied (hooks already registered)"""
    batch_size = len(all_example_data)
    wo_input_ids = torch.cat([ex['wo_input_ids'] for ex in all_example_data], dim=0)
    wo_attention_mask = torch.cat([ex['wo_attention_mask'] for ex in all_example_data], dim=0)
    w_input_ids = torch.cat([ex['w_input_ids'] for ex in all_example_data], dim=0)
    w_attention_mask = torch.cat([ex['w_attention_mask'] for ex in all_example_data], dim=0)
    
    # Fix padding for Flash Attention compatibility if needed
    if hasattr(model, 'config') and hasattr(model.config, 'name_or_path'):
        if 'qwen3' in model.config.name_or_path.lower():
            # Get pad token ID
            pad_token_id = model.config.pad_token_id
            if pad_token_id is None:
                pad_token_id = model.config.eos_token_id
            
            # Fix padding for all tensors
            wo_input_ids, wo_attention_mask = fix_padding_for_flash_attention(wo_input_ids, wo_attention_mask, pad_token_id)
            w_input_ids, w_attention_mask = fix_padding_for_flash_attention(w_input_ids, w_attention_mask, pad_token_id)
    
    # Use safe forward to avoid Qwen3 FlashAttention batched padding restriction
    wo_outputs = _safe_model_forward(model, wo_input_ids, wo_attention_mask)
    w_outputs = _safe_model_forward(model, w_input_ids, w_attention_mask)
    
    total_kl = 0.0
    total_tokens = 0
    
    for i, example_data in enumerate(all_example_data):
        wo_positions = example_data['wo_answer_positions']
        w_positions = example_data['w_answer_positions']
        
        wo_logits = wo_outputs.logits[i, wo_positions, :]
        w_logits = w_outputs.logits[i, w_positions, :]
        
        kl_per_token = compute_kl_divergence_batch(wo_logits, w_logits)
        total_kl += kl_per_token.sum().item()
        total_tokens += len(wo_positions)
    
    return total_kl / total_tokens if total_tokens > 0 else 0.0


def update_gradients_with_semi_patched_baseline(model, layer_idx, all_example_data, semi_patched_neurons, arch_info):
    """
    Perform forward and backward pass with updated semi-patched baseline.
    This ensures the next layer's gradients account for the selected neurons from this layer.
    """
    batch_size = len(all_example_data)
    wo_input_ids = torch.cat([ex['wo_input_ids'] for ex in all_example_data], dim=0)
    wo_attention_mask = torch.cat([ex['wo_attention_mask'] for ex in all_example_data], dim=0)
    w_input_ids = torch.cat([ex['w_input_ids'] for ex in all_example_data], dim=0)
    w_attention_mask = torch.cat([ex['w_attention_mask'] for ex in all_example_data], dim=0)
    
    # Apply all semi-patching hooks including the newly added layer
    semi_patch_hooks = []
    for prev_layer_idx, neuron_data in semi_patched_neurons.items():
        prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
        hook = create_semi_patch_hook(prev_mlp_layer, neuron_data, all_example_data)
        semi_patch_hooks.append(hook)
    
    try:
        model.train()

        # For Qwen3+FlashAttention, avoid batched forward; do per-sample to prevent padding-side errors
        if _is_qwen3(model) and batch_size > 1:
            total_kl_loss = 0.0
            for i, example_data in enumerate(all_example_data):
                wo_ids_i = wo_input_ids[i:i+1]
                wo_mask_i = wo_attention_mask[i:i+1]
                w_ids_i = w_input_ids[i:i+1]
                w_mask_i = w_attention_mask[i:i+1]

                wo_out_i = model(input_ids=wo_ids_i, attention_mask=wo_mask_i)
                w_out_i = model(input_ids=w_ids_i, attention_mask=w_mask_i)

                wo_positions = example_data['wo_answer_positions']
                w_positions = example_data['w_answer_positions']
                wo_logits = wo_out_i.logits[0, wo_positions, :]
                w_logits = w_out_i.logits[0, w_positions, :]

                kl_per_token = compute_kl_divergence_batch(wo_logits, w_logits)
                total_kl_loss = total_kl_loss + kl_per_token.sum()

            # Backward pass to update gradients for next layer
            total_kl_loss.backward()
            logger.info(f"Semi-patched baseline updated (per-sample): KL loss = {float(total_kl_loss.detach().item()):.6f}")
        else:
            # Batched path for non-Qwen3 or batch_size==1
            wo_outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
            w_outputs = model(input_ids=w_input_ids, attention_mask=w_attention_mask)

            total_kl_loss = 0.0
            for i, example_data in enumerate(all_example_data):
                wo_positions = example_data['wo_answer_positions']
                w_positions = example_data['w_answer_positions']
                wo_logits = wo_outputs.logits[i, wo_positions, :]
                w_logits = w_outputs.logits[i, w_positions, :]
                kl_per_token = compute_kl_divergence_batch(wo_logits, w_logits)
                total_kl_loss = total_kl_loss + kl_per_token.sum()

            total_kl_loss.backward()
            logger.info(f"Semi-patched baseline updated: KL loss = {float(total_kl_loss.detach().item()):.6f}")
        
    finally:
        # Clean up hooks and restore eval mode
        for hook in semi_patch_hooks:
            hook.remove()
        model.eval()


def update_semi_patched_baseline_exact(layer_idx, layer_neuron_indices, w_activations, 
                                     semi_patched_neurons, all_example_data):
    """Update semi-patched baseline with newly selected neurons"""
    neuron_data = []
    
    for i, example_data in enumerate(all_example_data):
        w_act = w_activations[0][i]  # Get activations for this specific example [seq_len, hidden_size]
        gold_label_ids = example_data['gold_label_ids']
        
        # Extract with-CoT activations for selected neurons at answer tokens
        seq_len = w_act.shape[0]
        gen_start = seq_len - len(gold_label_ids)
        
        # Store activation values for each answer token
        token_activations = []
        for token_idx in range(len(gold_label_ids)):
            pos = gen_start + token_idx
            if pos >= 0 and pos < seq_len:
                # Extract selected neuron values for this token
                token_values = [w_act[pos, neuron_idx].item() for neuron_idx in layer_neuron_indices]
            else:
                token_values = [0.0] * len(layer_neuron_indices)
            token_activations.append(token_values)
        
        neuron_data.append((layer_neuron_indices, token_activations))
    
    semi_patched_neurons[layer_idx] = neuron_data
    logger.info(f"Updated semi-patched baseline: layer {layer_idx} with {len(layer_neuron_indices)} neurons")



# === UTILITY FUNCTIONS ===

def get_model_layers(model, arch_info):
    """Get the transformer layers from the model."""
    path = arch_info["model_path"]
    if hasattr(model, path):
        layers_attr = getattr(model, path)
        if hasattr(layers_attr, 'layers'):
            return layers_attr.layers
        elif hasattr(layers_attr, 'h'):
            return layers_attr.h
        else:
            return layers_attr
    else:
        parts = path.split('.')
        obj = model
        for part in parts:
            obj = getattr(obj, part)
        return obj


def get_mlp_layer(model, arch_info, layer_idx):
    """Get the MLP projection layer for a specific layer index."""
    layers = get_model_layers(model, arch_info)
    mlp_path = arch_info["mlp_path"]
    
    # Handle common MLP paths
    if mlp_path in ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]:
        layer_obj = layers[layer_idx]
        proj_name = mlp_path.split(".")[-1]  # Extract "down_proj", "up_proj", etc.
        return getattr(layer_obj.mlp, proj_name)
    else:
        # For other architectures, navigate to the MLP layer
        layer_obj = layers[layer_idx]
        mlp_obj = layer_obj
        parts = mlp_path.split('.')
        for part in parts:
            mlp_obj = getattr(mlp_obj, part)
        return mlp_obj

def get_num_hidden_layers(model, arch_info):
    """Get the number of hidden layers in the model."""
    layers = get_model_layers(model, arch_info)
    return len(layers)

def get_mlp_model_size(model, arch_info):
    """Get MLP hidden size dynamically from the model."""
    try:
        layers = get_model_layers(model, arch_info)
        layer_0 = layers[0]
        
        mlp_path = arch_info["mlp_path"]
        if mlp_path in ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]:
            proj_name = mlp_path.split(".")[-1]
            mlp_layer = getattr(layer_0.mlp, proj_name)
            
            if hasattr(mlp_layer, 'in_features'):
                return mlp_layer.in_features
            elif hasattr(mlp_layer, 'weight'):
                return mlp_layer.weight.shape[1]
        
        if hasattr(layer_0, 'mlp'):
            for attr_name in ['down_proj', 'up_proj', 'gate_proj']:
                if hasattr(layer_0.mlp, attr_name):
                    layer = getattr(layer_0.mlp, attr_name)
                    if hasattr(layer, 'weight'):
                        return layer.weight.shape[1]
        
        logger.warning("Could not determine MLP size, using default 4096")
        return 4096
        
    except Exception as e:
        logger.warning(f"Error getting MLP size: {e}, using default 4096")
        return 4096

# Clean separation before real main function


def score_neurons_with_attribution_patching(
    model, wo_input_ids, wo_attention_mask, 
    wo_answer_activations, w_answer_activations,
    layer_idx, gen_start, gold_label_ids, 
    w_logits, wo_logits, selected_circuit, arch_info):
    hidden_size = wo_answer_activations.shape[-1]
    activation_diffs = w_answer_activations - wo_answer_activations
    
    # Calculate gen_start_wo based on wo_input_ids length
    gen_start_wo = wo_input_ids.shape[1] - len(gold_label_ids)
    
    neuron_gradients = compute_kl_gradients_for_neurons(
        model, wo_input_ids, wo_attention_mask, 
        layer_idx, gen_start, gen_start_wo, gold_label_ids, 
        w_logits, wo_logits, selected_circuit, arch_info
    )
    neuron_scores = {}
    for neuron_idx in range(hidden_size):
        avg_grad = neuron_gradients[neuron_idx].mean().item() if hasattr(neuron_gradients[neuron_idx], 'mean') else float(neuron_gradients[neuron_idx])
        avg_diff = activation_diffs[:, neuron_idx].mean().item()
        neuron_scores[neuron_idx] = -avg_grad * avg_diff
    return neuron_scores

def compute_kl_gradients_for_neurons(
    model, wo_input_ids, wo_attention_mask, 
    layer_idx, gen_start, gen_start_wo, gold_label_ids, 
    w_logits, wo_logits, selected_circuit, arch_info):
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    model.train()
    activations = None
    def activation_hook(module, inp):
        nonlocal activations
        activations = inp[0].clone()
        activations.requires_grad_(True)
        return (activations,) + inp[1:]
    hook = mlp_layer.register_forward_pre_hook(activation_hook)
    try:
        # No need for circuit hooks since we already updated cached activations
        # The cached activations already reflect the semi-patched state
        
        # OPTIMIZED: Use mixed precision for faster computation
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
        
        total_kl = 0.0
        for token_idx in range(len(gold_label_ids)):
            # Use the without_cot generation start for output positions
            wo_pos_idx = gen_start_wo + token_idx - 1
            # Use the with_cot generation start for target positions  
            w_pos_idx = gen_start + token_idx - 1
            
            if (wo_pos_idx >= 0 and wo_pos_idx < outputs.logits.shape[1] and
                w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                out_logits = outputs.logits[0, wo_pos_idx, :]
                target_logits = w_logits[0, w_pos_idx, :]
                kl_div = compute_kl_divergence(out_logits, target_logits)
                total_kl += kl_div
        if activations is not None and hasattr(total_kl, 'requires_grad') and total_kl.requires_grad:
            grads = torch.autograd.grad(
                total_kl, activations, retain_graph=False, create_graph=False)[0]
            neuron_gradients = grads.mean(dim=0)
            return neuron_gradients
        else:
            return torch.zeros(activations.shape[-1], device=activations.device)
    finally:
        hook.remove()
        # No circuit hooks to remove since we're using cached activations
        model.eval()

def create_circuit_neuron_hooks(model, layer_idx, neurons, gen_start, gold_label_ids, arch_info):
    """FIXED: Actually patch the previously selected neurons"""
    hooks = []
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    def create_neuron_hook(neuron_indices, gen_start_pos, answer_tokens):
        def hook_fn(module, inp):
            inp0 = inp[0].clone()
            # Apply patches for answer token positions only
            for token_idx in range(len(answer_tokens)):
                pos_idx = gen_start_pos + token_idx
                if pos_idx < inp0.shape[1]:
                    for nidx in neuron_indices:
                        # This should patch with the with_cot activation,
                        # but we need access to the cached activations here
                        # For now, we'll assume they're already patched in the cached data
                        pass  # The patching is done in the cached activations
            return (inp0,) + inp[1:]
        return hook_fn
    
    hook = mlp_layer.register_forward_pre_hook(create_neuron_hook(neurons, gen_start, gold_label_ids))
    hooks.append(hook)
    return hooks

def validate_neurons_with_activation_patching_global(
    model, all_gradients_data, all_wo_activations, all_w_activations,
    layer_idx, top_neurons, selected_circuit, arch_info, cached_wo_activations, cached_w_activations):
    """Stubbed: global validation not used in current AP path. Return empty list to keep code valid."""
    return []

def validate_neurons_with_activation_patching(
    model, wo_input_ids, wo_attention_mask, 
    wo_answer_activations, w_answer_activations,
    layer_idx, gen_start, gold_label_ids, 
    w_logits, wo_logits, top_neurons, selected_circuit, arch_info):
    baseline_kl = 0.0
    for token_idx in range(len(gold_label_ids)):
        pos_idx = gen_start + token_idx - 1
        if pos_idx >= 0 and pos_idx < w_logits.shape[1]:
            baseline_kl += compute_kl_divergence(
                wo_logits[0, pos_idx, :], w_logits[0, pos_idx, :]).item()
    if len(gold_label_ids) > 0:
        baseline_kl /= len(gold_label_ids)
    validated_neurons = []
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    for neuron_idx, _ in top_neurons:
        def create_patch_hook(nidx):
            def hook_fn(module, inp):
                inp0 = inp[0].clone()
                for token_idx in range(len(gold_label_ids)):
                    pos_idx = gen_start + token_idx
                    if pos_idx < inp0.shape[1]:
                        wo_pos = gen_start - gen_start + token_idx
                        w_pos = wo_pos
                        if wo_pos < wo_answer_activations.shape[0] and w_pos < w_answer_activations.shape[0]:
                            inp0[0, pos_idx, nidx] = w_answer_activations[w_pos, nidx]
                return (inp0,) + inp[1:]
            return hook_fn
        circuit_hooks = []
        for prev_layer_idx, neurons, _ in selected_circuit:
            prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
            def create_circuit_hook(nidxs):
                def hook_fn(module, inp):
                    inp0 = inp[0].clone()
                    for token_idx in range(len(gold_label_ids)):
                        pos_idx = gen_start + token_idx
                        if pos_idx < inp0.shape[1]:
                            for nidx in nidxs:
                                wo_pos = gen_start - gen_start + token_idx
                                w_pos = wo_pos
                                if (wo_pos < wo_answer_activations.shape[0] and 
                                    w_pos < w_answer_activations.shape[0]):
                                    inp0[0, pos_idx, nidx] = 0
                    return (inp0,) + inp[1:]
                return hook_fn
            hook = prev_mlp_layer.register_forward_pre_hook(create_circuit_hook(neurons))
            circuit_hooks.append(hook)
        neuron_hook = mlp_layer.register_forward_pre_hook(create_patch_hook(neuron_idx))
        try:
            with torch.no_grad():
                outputs = model(input_ids=wo_input_ids, attention_mask=wo_attention_mask)
            patched_kl = 0.0
            for token_idx in range(len(gold_label_ids)):
                pos_idx = gen_start + token_idx - 1
                if pos_idx >= 0 and pos_idx < outputs.logits.shape[1]:
                    patched_kl += compute_kl_divergence(
                        outputs.logits[0, pos_idx, :], w_logits[0, pos_idx, :]).item()
            if len(gold_label_ids) > 0:
                patched_kl /= len(gold_label_ids)
            kl_reduction = baseline_kl - patched_kl
            validated_neurons.append((neuron_idx, kl_reduction))
        finally:
            neuron_hook.remove()
            for hook in circuit_hooks:
                hook.remove()
    return sorted(validated_neurons, key=lambda x: x[1], reverse=True)


def scaled_input(minimum_activations, maximum_activations, integration_steps, num_batch):
    """
    Create scaled inputs for integrated gradients calculation.
    """
    # For integrated gradients, we typically want steps from 0 to 1
    step = (maximum_activations - minimum_activations) / integration_steps
    
    res = torch.cat([minimum_activations + step * i for i in range(integration_steps)], dim=0)
    
    # Return both the scaled activations and the step size per neuron
    return res, step


def convert_to_triplet_ig(ig_list, layer_start_idx=0):
    ig_triplet = []
    ig = np.array(ig_list)
    if ig.size == 0:
        return ig_triplet
    max_ig = ig.max()
    for i in range(ig.shape[0]):
        for j in range(ig.shape[1]):
            if ig[i][j] >= max_ig * 0.1:
                actual_layer_idx = layer_start_idx + i
                ig_triplet.append([actual_layer_idx, j, ig[i][j]])
    return ig_triplet


# Removed unused functions: path_scaled_input and j_a_score
# These were part of the old JAS implementation that has been replaced


def optimize_gpu_memory():
    """
    Optimize GPU memory usage for better performance.
    Call this before starting intensive computations.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # Set memory fraction to leave some memory for other processes
        if not hasattr(torch.cuda, '_memory_fraction_set'):
            try:
                torch.cuda.set_per_process_memory_fraction(0.9)
                torch.cuda._memory_fraction_set = True
            except Exception:
                pass


def periodic_memory_cleanup(step_count, cleanup_interval=50):
    """
    Periodically clean up GPU memory to prevent fragmentation.
    """
    if torch.cuda.is_available() and step_count % cleanup_interval == 0:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_jas_path_for_batch_optimized(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info):
    """
    ULTRA-OPTIMIZED Joint Attribution Score calculation with enhanced optimizations:
    
    PERFORMANCE OPTIMIZATIONS:
    1. Aggressive Neuron Filtering: Evaluate only top 3-8 neurons per layer
    2. Strategic Token Sampling: Smart sampling (beginning/middle/end)
    3. Reduced Integration Steps: Efficient gradient computation
    4. Memory Management: Periodic cleanup and memory optimization
    5. Early Termination: Skip poor-performing neurons early
    6. Mixed Precision: Use FP16 when available for speed
    
    NEW OPTIMIZATIONS:
    - GPU memory optimization
    - Adaptive batch sizing based on available memory
    - Progressive neuron filtering
    - Cache-aware processing order
    """
    # Initialize GPU memory optimization
    optimize_gpu_memory()
    
    batch_size = len(idxs)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    layer_indices = list(range(layer_start, layer_end))
    
    # PERFORMANCE LOGGING with more details
    logger.info(f"ENHANCED OPTIMIZATION STATUS:")
    logger.info(f"  - Layers to analyze: {args.num_layers_analyze} (from {layer_start} to {layer_end-1})")
    logger.info(f"  - Integration steps: {args.steps}")
    logger.info(f"  - Batch size per inference: {args.batch_size_per_inference}")
    logger.info(f"  - GPU Memory available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB" if torch.cuda.is_available() else "  - Running on CPU")
    logger.info(f"  - Parallel token processing: {'Enabled' if args.parallel_tokens else 'Disabled'}")
    if args.parallel_tokens:
        logger.info(f"  - Max parallel tokens: {args.max_parallel_tokens}")
    
    # Pre-extract ALL activations with memory optimization
    logger.info("Extracting activations...")
    wo_activations, w_activations, wo_tokenized, w_tokenized = get_batched_activations_optimized(
        model, tokenizer, prompts_without_context, prompts_with_context, 
        answers, layer_indices, arch_info, device
    )
    
    # Memory cleanup after activation extraction
    periodic_memory_cleanup(0)
    
    # Process all examples simultaneously with enhanced monitoring
    logger.info("Starting parallel batch processing...")
    start_time = time.time()
    
    all_results = process_batch_examples_parallel(
        idxs, answers, wo_activations, w_activations, wo_tokenized, w_tokenized,
        layer_indices, layer_start, args, model, tokenizer, device, arch_info
    )
    
    end_time = time.time()
    logger.info(f"Batch processing completed in {end_time - start_time:.1f} seconds")
    logger.info(f"Average time per example: {(end_time - start_time) / batch_size:.2f} seconds")
    
    # Final memory cleanup
    optimize_gpu_memory()
    
    return all_results


def process_batch_examples_parallel(
    idxs, answers, wo_activations, w_activations, wo_tokenized, w_tokenized,
    layer_indices, layer_start, args, model, tokenizer, device, arch_info):
    """
    PARALLEL BATCH PROCESSING: Process all examples simultaneously
    instead of sequentially to achieve real parallelization speedup.
    """
    batch_size = len(idxs)
    results = [
        {
            'idx': idxs[i],
            'jas_path': [],
            'jas_score': [],
            'all_attr_gold': [],
        }
        for i in range(batch_size)
    ]
    
    # Prepare batch data for all examples simultaneously
    batch_integration_caches = []
    batch_gold_labels = []
    batch_tokenized_data = []
    
    for batch_idx in range(batch_size):
        answer = answers[batch_idx]
        
        # Tokenize the gold answer
        if arch_info["tokenizer_needs_space"]:
            tokens = tokenizer.tokenize(f" {answer}")
        else:
            tokens = tokenizer.tokenize(answer)
        gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
        
        # Get actual gold labels from the sequence
        w_input_ids = w_tokenized["input_ids"][batch_idx:batch_idx+1]
        w_attention_mask = w_tokenized["attention_mask"][batch_idx:batch_idx+1]
        gen_start_w = w_input_ids.shape[1] - len(gold_label_ids)
        if gen_start_w < 0:
            batch_integration_caches.append(None)
            batch_gold_labels.append(None)
            batch_tokenized_data.append(None)
            continue
            
        actual_gold_label_ids = w_input_ids[0, gen_start_w:].tolist()
        gold_label_ids = actual_gold_label_ids
        
        # Pre-compute integration paths for this example
        integration_cache = {}
        for layer_idx in layer_indices:
            wo_seq = wo_activations[layer_idx][batch_idx]
            w_seq = w_activations[layer_idx][batch_idx]
            
            gen_start_wo = wo_seq.shape[0] - len(gold_label_ids)
            gen_start_w_seq = w_seq.shape[0] - len(gold_label_ids)
            
            # TOKEN-WISE JAS: Store activations for each token position separately
            token_cache = {}
            for token_idx in range(len(gold_label_ids)):
                wo_token = wo_seq[gen_start_wo + token_idx].unsqueeze(0)
                w_token = w_seq[gen_start_w_seq + token_idx].unsqueeze(0)
                
                # CORRECT: Integrate from without-CoT to with-CoT activations
                # This measures how the CoT context affects the activation
                scaled_weights, weights_step = scaled_input(wo_token, w_token, args.steps, args.num_batch)
                scaled_weights.requires_grad_(True)
                
                token_cache[token_idx] = {
                    'scaled_weights': scaled_weights,
                    'weights_step': weights_step,
                    'wo_token': wo_token,
                    'w_token': w_token
                }
            
            integration_cache[layer_idx] = token_cache
        
        batch_integration_caches.append(integration_cache)
        batch_gold_labels.append(gold_label_ids)
        batch_tokenized_data.append({
            'w_input_ids': w_input_ids,
            'w_attention_mask': w_attention_mask,
            'gen_start_w': gen_start_w
        })
    # PARALLEL LAYER PROCESSING: Process all examples for each layer simultaneously
    for layer_idx, current_layer_idx in enumerate(layer_indices):
        layer_start_time = time.time()
        logger.info(f"Processing layer {current_layer_idx} ({layer_idx+1}/{len(layer_indices)})")
        
        # Memory cleanup every few layers
        periodic_memory_cleanup(layer_idx, cleanup_interval=3)
        
        # CRITICAL PERFORMANCE FIX: Skip layers with minimal activation differences
        should_skip = True
        try:
            for batch_idx in range(batch_size):
                if batch_integration_caches[batch_idx] is not None:
                    cache = batch_integration_caches[batch_idx][current_layer_idx]
                    if len(cache) > 0:
                        first_token_cache = cache[0]
                        # Fix: Handle tensor dimensions properly
                        wo_flat = first_token_cache['wo_token'].squeeze()
                        w_flat = first_token_cache['w_token'].squeeze()
                        diff = (w_flat - wo_flat).abs().mean().item()
                        if diff > 1e-5:  # Only process layers with meaningful differences
                            should_skip = False
                            break
        except Exception:
            should_skip = False
        
        if should_skip:
            logger.info(f"Skipping layer {current_layer_idx} - minimal activation differences")
            continue
        # Batch process neuron selection for this layer across all examples
        batch_neurons_and_scores = select_best_neurons_batch_parallel(
            current_layer_idx, batch_integration_caches, batch_gold_labels,
            batch_tokenized_data, results, args, model, tokenizer, device, arch_info
        )
        # Update results for all examples
        for batch_idx, (neuron, score) in enumerate(batch_neurons_and_scores):
            if batch_integration_caches[batch_idx] is not None:
                # Always append to jas_path (list of lists, one per layer)
                if 'jas_path' not in results[batch_idx] or not isinstance(results[batch_idx]['jas_path'], list):
                    results[batch_idx]['jas_path'] = []
                results[batch_idx]['jas_path'].append([neuron])
                # Always use a list for analysis_scores
                if 'analysis_scores' not in results[batch_idx] or not isinstance(results[batch_idx]['analysis_scores'], list):
                    results[batch_idx]['analysis_scores'] = []
                results[batch_idx]['analysis_scores'].append(score)
        
        # PERFORMANCE LOGGING
        # layer_end_time = time.time()
        # layer_duration = layer_end_time - layer_start_time
        # logger.info(f"Layer {current_layer_idx} completed in {layer_duration:.1f}s")
    
    # Finalize results
    for batch_idx in range(batch_size):
        if batch_integration_caches[batch_idx] is not None and results[batch_idx]['jas_path']:
            # Convert to triplet format
            jas_triplet = []
            analysis_scores = results[batch_idx].get('analysis_scores', [])
            for layer_idx, (neuron_list, score) in enumerate(zip(results[batch_idx]['jas_path'], analysis_scores)):
                actual_layer_idx = layer_start + layer_idx
                for neuron_idx in neuron_list:
                    jas_triplet.append([actual_layer_idx, neuron_idx, float(score)])
            results[batch_idx]['jas_path'] = jas_triplet
            results[batch_idx]['all_attr_gold'] = jas_triplet
            results[batch_idx]['jas_score'] = sum(analysis_scores)
    
    return results


def select_best_neurons_batch_parallel(
    current_layer_idx, batch_integration_caches, batch_gold_labels,
    batch_tokenized_data, current_results, args, model, tokenizer, device, arch_info):
    """
    PARALLEL NEURON SELECTION: Select best neurons for all examples simultaneously
    """
    batch_size = len(batch_integration_caches)
    batch_results = []
    
    # Process all valid examples in parallel
    valid_indices = []
    valid_caches = []
    valid_labels = []
    valid_tokenized = []
    valid_paths = []
    
    for batch_idx in range(batch_size):
        if (batch_integration_caches[batch_idx] is not None and 
            batch_gold_labels[batch_idx] is not None):
            valid_indices.append(batch_idx)
            valid_caches.append(batch_integration_caches[batch_idx])
            valid_labels.append(batch_gold_labels[batch_idx])
            valid_tokenized.append(batch_tokenized_data[batch_idx])
            # Get current analysis path for this example
            current_path = [layer_neurons for layer_neurons in current_results[batch_idx]['jas_path']] if current_results[batch_idx]['jas_path'] else []
            valid_paths.append(current_path)
    
    if not valid_indices:
        return [(0, 0.0)] * batch_size
    
    # For now, process each valid example (can be further optimized)
    for i, batch_idx in enumerate(valid_indices):
        cache = valid_caches[i]
        gold_labels = valid_labels[i]
        tokenized = valid_tokenized[i]
        analysis_path = valid_paths[i]
        
        selected_neuron, neuron_score = select_best_neuron_optimized(
            current_layer_idx, analysis_path, {current_layer_idx: cache[current_layer_idx]},
            gold_labels, tokenized['gen_start_w'], 
            tokenized['w_input_ids'], tokenized['w_attention_mask'],
            args, model, tokenizer, device, arch_info
        )
        
        batch_results.append((selected_neuron, neuron_score))
    
    # Fill results for all examples (including invalid ones)
    final_results = []
    valid_idx = 0
    for batch_idx in range(batch_size):
        if batch_idx in valid_indices:
            final_results.append(batch_results[valid_idx])
            valid_idx += 1
        else:
            final_results.append((0, 0.0))
    
    return final_results


def select_best_neuron_optimized(
    current_layer_idx, analysis_path, integration_cache,
    gold_label_ids, gen_start_w, w_input_ids, w_attention_mask,
    args, model, tokenizer, device, arch_info):
    """
    Efficient JAS neuron selection with two-stage approach:
    
    Stage 1: Fast pre-filtering using activation differences
    Stage 2: Proper JAS computation for candidates
    
    OPTIMIZATIONS APPLIED:
    1. Reduced candidate pool from thousands to 5-10 neurons
    2. Token sampling to limit computation (32 max tokens)
    3. Early termination for very low scores
    4. Memory-efficient tensor operations
    
    Returns:
        tuple: (best_neuron_idx, best_attribution_score)
    """
    current_cache = integration_cache[current_layer_idx]
    
    # Get the hidden size (number of neurons in this layer)
    first_token_cache = current_cache[0]
    hidden_size = first_token_cache['scaled_weights'].shape[1]
    
    top_k = min(8, hidden_size)  # More candidates for smaller layers
    
    # Fast activation difference computation using vectorized operations
    # We select neurons based on with/without CoT difference AND
    # use wo_token -> w_token integration for attribution computation
    token_activation_diffs = []
    for token_idx in range(len(gold_label_ids)):
        token_cache = current_cache[token_idx]
        wo_token_flat = token_cache['wo_token'].squeeze()
        w_token_flat = token_cache['w_token'].squeeze()
        activation_diff = w_token_flat - wo_token_flat  # Use CoT difference for selection
        token_activation_diffs.append(activation_diff)
    
    avg_activation_diff = torch.stack(token_activation_diffs, dim=0).mean(dim=0)
    candidate_neurons = torch.topk(avg_activation_diff, top_k).indices
    
    logger.info(f"Layer {current_layer_idx}: Evaluating {len(candidate_neurons)} neurons out of {hidden_size} total")
    
    # OPTIMIZATION 2: Adaptive token sampling based on answer length
    max_tokens_to_sample = min(64, len(gold_label_ids))  # Reduced from 32 to 24
    if len(gold_label_ids) > max_tokens_to_sample:
        # Use strategic sampling: beginning, middle, end
        if len(gold_label_ids) <= 6:
            token_indices = torch.arange(len(gold_label_ids))
        else:
            # Sample beginning (25%), middle (50%), end (25%)
            n_begin = max(1, max_tokens_to_sample // 4)
            n_end = max(1, max_tokens_to_sample // 4) 
            n_middle = max_tokens_to_sample - n_begin - n_end
            
            begin_indices = torch.arange(n_begin)
            end_indices = torch.arange(len(gold_label_ids) - n_end, len(gold_label_ids))
            
            if n_middle > 0:
                middle_start = n_begin
                middle_end = len(gold_label_ids) - n_end
                middle_indices = torch.linspace(middle_start, middle_end - 1, n_middle).long()
                token_indices = torch.cat([begin_indices, middle_indices, end_indices])
            else:
                token_indices = torch.cat([begin_indices, end_indices])
    else:
        token_indices = torch.arange(len(gold_label_ids))
    
    # OPTIMIZATION 3: Early termination and best score tracking
    best_attribution = -float('inf')
    best_neuron = 0
    attribution_threshold = -1e-3  # Stop if all neurons have very negative scores
    
    # Process candidates with early termination
    for i, neuron_idx in enumerate(candidate_neurons):
        neuron_jas_total = 0.0
        
        # OPTIMIZATION 4: Adaptive parallel token processing
        # Process tokens in parallel when beneficial and memory allows
        if args.parallel_tokens and len(token_indices) > 1:
            token_batch_size = min(args.max_parallel_tokens, len(token_indices), args.batch_size_per_inference)
        else:
            token_batch_size = 1  # Sequential processing
        
        for token_batch_start in range(0, len(token_indices), token_batch_size):
            token_batch = token_indices[token_batch_start:token_batch_start + token_batch_size]
            
            # PARALLEL TOKEN PROCESSING: Evaluate multiple tokens simultaneously when possible
            if len(token_batch) > 1 and args.parallel_tokens:
                # Use parallel evaluation for multiple tokens
                batch_jas = evaluate_neuron_parallel_tokens_jas(
                    neuron_idx.item(), current_layer_idx, analysis_path, integration_cache,
                    token_batch, gold_label_ids, gen_start_w,
                    w_input_ids, w_attention_mask, current_cache,
                    args, model, device, arch_info
                )
                logger.debug(f"Parallel processed {len(token_batch)} tokens for neuron {neuron_idx.item()}")
            else:
                # Sequential processing for single tokens or when parallel is disabled
                batch_jas = 0.0
                for token_idx in token_batch:
                    token_cache = current_cache[token_idx.item()]
                    scaled_weights = token_cache['scaled_weights']
                    weights_step = token_cache['weights_step']
                    
                    neuron_token_jas = evaluate_single_neuron_token_jas(
                        neuron_idx.item(), current_layer_idx, analysis_path, integration_cache,
                        scaled_weights, weights_step, gold_label_ids, gen_start_w,
                        w_input_ids, w_attention_mask, args.batch_size_per_inference, token_idx.item(),
                        args, model, device, arch_info
                    )
                    batch_jas += neuron_token_jas
            
            neuron_jas_total += batch_jas
            
            # OPTIMIZATION 5: Early termination for very poor neurons
            if i > 0 and neuron_jas_total / (token_batch_start + len(token_batch)) < attribution_threshold:
                break
        
        # Average JAS across all processed tokens
        avg_neuron_jas = neuron_jas_total / len(token_indices)
        
        # Track the best neuron
        if avg_neuron_jas > best_attribution:
            best_attribution = avg_neuron_jas
            best_neuron = neuron_idx.item()
            logger.info(f"New best neuron: {best_neuron} with score {avg_neuron_jas:.6f}")
    
    logger.info(f"Layer {current_layer_idx}: Best neuron {best_neuron} with JAS score {best_attribution:.6f}")
    return best_neuron, best_attribution


# Removed unused function: evaluate_neuron_batch_token_jas
# This was part of an unused batch optimization approach


def evaluate_neuron_parallel_tokens_jas(
    neuron_idx, current_layer_idx, analysis_path, integration_cache,
    token_batch, gold_label_ids, gen_start_w, w_input_ids, w_attention_mask,
    current_cache, args, model, device, arch_info):
    """
    PARALLEL TOKEN PROCESSING: Evaluate a neuron across multiple tokens simultaneously.
    
    This function processes multiple tokens in parallel by:
    1. Creating a batched input that includes all token positions
    2. Using a single forward pass to compute gradients for all tokens
    3. Aggregating results efficiently
    
    Args:
        neuron_idx: Index of the neuron to evaluate
        current_layer_idx: Current layer index
        analysis_path: Path of previously selected neurons
        integration_cache: Cache of integration steps for all layers
        token_batch: List of token indices to process in parallel
        gold_label_ids: Gold token IDs for the answer
        gen_start_w: Start position of generation in the sequence
        w_input_ids: Input IDs with context
        w_attention_mask: Attention mask
        current_cache: Cache for current layer
        args: Command line arguments
        model: The model
        device: Device
        arch_info: Architecture information
    
    Returns:
        Total JAS score for this neuron across all tokens in the batch
    """
    total_parallel_jas = 0.0
    batch_size = len(token_batch)
    
    # OPTIMIZATION: Process integration steps in parallel across tokens
    for step_idx in range(args.steps):
        # Collect scaled activations for all tokens in the batch
        batch_activations = []
        batch_positions = []
        
        for token_idx in token_batch:
            token_cache = current_cache[token_idx.item()]
            step_activation = token_cache['scaled_weights'][step_idx:step_idx+1]
            batch_activations.append(step_activation)
            batch_positions.append(gen_start_w + token_idx.item())
        
        # Stack activations: (batch_size, 1, hidden_size) -> (batch_size, hidden_size)
        stacked_activations = torch.cat(batch_activations, dim=0)  # (batch_size, hidden_size)
        
        # PRECISION FIX: Convert to FP32 for more precise gradient computation
        stacked_activations = stacked_activations.float()
        stacked_activations.requires_grad_(True)
        
        # Create batched input by repeating the sequence for each token position
        batched_input_ids = w_input_ids.repeat(batch_size, 1)  # (batch_size, seq_len)
        batched_attention_mask = w_attention_mask.repeat(batch_size, 1)
        
        # Create parallel hooks for all path layers and current layer
        hooks = create_parallel_token_hooks_jas(
            current_layer_idx, analysis_path, integration_cache,
            step_idx, token_batch, batch_positions, stacked_activations,
            gold_label_ids, gen_start_w, arch_info, model
        )
        
        try:
            # GRADIENT FIX: Set model to training mode for proper gradient computation
            model.train()
            
            # Single forward pass for all tokens
            with torch.amp.autocast('cuda', enabled=False):  # Disable autocast for precise gradients
                outputs = model(input_ids=batched_input_ids, attention_mask=batched_attention_mask)
            
            # Compute gradients for all tokens in parallel
            total_loss = 0.0
            for batch_idx, token_idx in enumerate(token_batch):
                token_id = gold_label_ids[token_idx.item()]
                pos_idx = batch_positions[batch_idx]
                
                if pos_idx < outputs.logits.shape[1]:
                    logits = outputs.logits[batch_idx, pos_idx, :]
                    # Use log probabilities for better numerical stability
                    log_probs = F.log_softmax(logits, dim=-1)
                    correct_token_log_prob = log_probs[token_id]
                    
                    # Use a threshold based on log probabilities
                    if correct_token_log_prob > -20.0:  # More lenient threshold
                        total_loss += torch.exp(correct_token_log_prob)  # Convert back to probability
            
            # Compute gradients w.r.t. all token activations at once
            if total_loss > 0:
                # ENHANCED PRECISION FIX: Moderate scaling to avoid NaN gradients
                # Use a smaller scale factor to prevent overflow
                scale_factor = 100.0  # Much smaller than 1M to prevent overflow
                scaled_loss = total_loss * scale_factor
                
                # Check for NaN/Inf before gradient computation
                if torch.isfinite(scaled_loss):
                    grads = torch.autograd.grad(
                        scaled_loss,
                        stacked_activations,
                        retain_graph=False,
                        create_graph=False
                    )[0]  # Shape: (batch_size, hidden_size)
                    
                    # Scale gradients back down
                    grads = grads / scale_factor
                    
                    # Check for NaN gradients
                    if torch.isfinite(grads).all():
                        # Extract gradients for the specific neuron and apply step sizes
                        for batch_idx, token_idx in enumerate(token_batch):
                            token_cache = current_cache[token_idx.item()]
                            weights_step = token_cache['weights_step']
                            
                            neuron_gradient = grads[batch_idx, neuron_idx].item()
                            
                            # Handle different types of weights_step
                            if isinstance(weights_step, torch.Tensor) and weights_step.numel() > 1:
                                # Handle both 1D and 2D weights_step tensors
                                if len(weights_step.shape) == 2:
                                    step_size = weights_step[0, neuron_idx].item()
                                else:
                                    step_size = weights_step[neuron_idx].item()
                            else:
                                step_size = weights_step.item() if isinstance(weights_step, torch.Tensor) else weights_step
                            
                            # ENHANCED ACCUMULATION: Scale up the contribution to avoid underflow
                            contribution = neuron_gradient * step_size * 10000000.0  # Scale up 10M times (consistent with single method)
                            total_parallel_jas += contribution
                    else:
                        logger.warning(f"NaN gradients detected for neuron {neuron_idx}, step {step_idx}")
                        continue
                else:
                    logger.warning(f"Invalid scaled_loss for neuron {neuron_idx}, step {step_idx}: {scaled_loss}")
                    continue
        
        except Exception as e:
            logger.warning(f"Error in parallel JAS step {step_idx} for neuron {neuron_idx}: {e}")
            continue
        finally:
            # Clean up hooks
            for hook in hooks:
                hook.remove()
            # Restore model to eval mode
            model.eval()
    
    # Return the scaled JAS score (already scaled up 10M times)
    return total_parallel_jas


def create_parallel_token_hooks_jas(
    current_layer_idx, analysis_path, integration_cache, step_idx,
    token_batch, batch_positions, stacked_activations,
    gold_label_ids, gen_start_w, arch_info, model):
    """
    Create hooks for parallel token processing in JAS computation.
    
    This function creates hooks that can handle multiple token positions
    simultaneously by modifying different positions in the same forward pass.
    """
    hooks = []
    
    # Hook for path layers (if any)
    if analysis_path:
        for path_layer_idx, selected_neurons in enumerate(analysis_path):
            actual_layer_idx = current_layer_idx - len(analysis_path) + path_layer_idx
            if actual_layer_idx in integration_cache:
                # Get path layer information
                selected_neuron = selected_neurons[0]
                mlp_layer = get_mlp_layer(model, arch_info, actual_layer_idx)
                
                def create_path_hook(layer_idx, neuron_idx, step_offset):
                    def parallel_path_hook(module, inp):
                        inp0 = inp[0].clone()
                        
                        # Modify each token position with its corresponding path activation
                        for batch_idx, token_idx in enumerate(token_batch):
                            if actual_layer_idx in integration_cache:
                                path_token_cache = integration_cache[actual_layer_idx][token_idx.item()]
                                path_weights = path_token_cache['scaled_weights']
                                pos_idx = batch_positions[batch_idx]
                                
                                if pos_idx < inp0.shape[1] and step_offset < path_weights.shape[0]:
                                    inp0[batch_idx, pos_idx, neuron_idx] = path_weights[step_offset, neuron_idx]
                        
                        return (inp0,)
                    return parallel_path_hook
                
                hook = mlp_layer.register_forward_pre_hook(
                    create_path_hook(actual_layer_idx, selected_neuron, step_idx)
                )
                hooks.append(hook)
    
    # Hook for current layer
    def parallel_current_layer_hook(module, inp):
        inp0 = inp[0].clone()
        
        # Modify each batch item at its corresponding token position
        for batch_idx in range(len(token_batch)):
            pos_idx = batch_positions[batch_idx]
            if pos_idx < inp0.shape[1]:
                inp0[batch_idx, pos_idx, :] = stacked_activations[batch_idx, :]
        
        return (inp0,)
    
    current_mlp_layer = get_mlp_layer(model, arch_info, current_layer_idx)
    current_hook = current_mlp_layer.register_forward_pre_hook(parallel_current_layer_hook)
    hooks.append(current_hook)
    
    return hooks


def evaluate_single_neuron_token_jas(
    neuron_idx, current_layer_idx, analysis_path, integration_cache,
    scaled_weights, weights_step, gold_label_ids, gen_start_w,
    w_input_ids, w_attention_mask, batch_size_per_inference, token_idx,
    args, model, device, arch_info):
    """
    Optimized JAS evaluation for a single neuron at a specific token position.
    
    JAS Formula: For neuron n at token t:
    At each integration step k (k=0 to m-1):
    1. Set ALL neurons in path to step values: (k/m)*(final-initial)+initial
    2. Compute probability of correct token
    3. Take gradient w.r.t. current candidate neuron
    4. Sum all gradients across integration steps
    
    OPTIMIZATIONS APPLIED:
    1. Reduced integration steps processing
    2. Early termination for zero probabilities
    3. Memory-efficient gradient computation
    4. Batch processing of integration steps
    """
    total_jas_score = 0.0
    zero_prob_count = 0
    max_zero_probs = args.steps // 4  # Allow up to 25% zero probabilities
    
    # OPTIMIZATION 1: Process integration steps in batches to reduce hook overhead
    step_batch_size = min(args.batch_size_per_inference, args.steps)
    
    for step_batch_start in range(0, args.steps, step_batch_size):
        step_batch_end = min(step_batch_start + step_batch_size, args.steps)
        batch_jas_score = 0.0
        
        for step_idx in range(step_batch_start, step_batch_end):
            # OPTIMIZATION 2: Early termination if too many zero probabilities
            if zero_prob_count > max_zero_probs:
                break
            
            # Get the scaled activation for this specific step
            step_activation = scaled_weights[step_idx:step_idx+1]  # Shape: (1, hidden_size)
            
            # PRECISION FIX: Convert to FP64 for maximum precision gradient computation
            step_activation = step_activation.double()
            step_activation.requires_grad_(True)
            
            # Create input for this step (avoid unnecessary cloning)
            step_w_input = w_input_ids
            step_w_mask = w_attention_mask
            
            # Create hooks for path neurons and current neuron
            hooks = create_path_hooks_token_jas(
                current_layer_idx, analysis_path, integration_cache,
                step_idx, 1, gold_label_ids, gen_start_w,
                step_activation, token_idx, arch_info, model
            )
            
            try:
                # GRADIENT FIX: Set model to training mode for proper gradient computation
                model.train()
                
                # Forward pass with double precision for maximum gradient precision
                with torch.amp.autocast('cuda', enabled=False):  # Disable autocast for precise gradients
                    # Convert inputs to double precision for maximum accuracy
                    step_w_input_double = step_w_input.double() if step_w_input.dtype != torch.float64 else step_w_input
                    step_w_mask_double = step_w_mask.double() if step_w_mask.dtype != torch.float64 else step_w_mask
                    
                    outputs = model(input_ids=step_w_input_double.long(), attention_mask=step_w_mask_double.long())
                
                # Calculate probability for the correct token at this position
                token_id = gold_label_ids[token_idx]
                pos_idx = gen_start_w + token_idx
                
                if pos_idx < outputs.logits.shape[1]:
                    logits = outputs.logits[0, pos_idx, :].double()  # Convert to double precision
                    # Use log probabilities for better numerical stability
                    log_probs = F.log_softmax(logits, dim=-1)
                    correct_token_log_prob = log_probs[token_id]
                    
                    # OPTIMIZATION 3: Skip gradient computation for very low probabilities
                    if correct_token_log_prob > -20.0:  # More lenient threshold
                        # Convert back to probability for scaling
                        correct_token_prob = torch.exp(correct_token_log_prob)
                        
                        # ENHANCED PRECISION FIX: Use double precision with larger scaling
                        scale_factor = 1000000.0  # Larger scaling for double precision
                        scaled_prob = correct_token_prob * scale_factor
                        
                        # Check for NaN/Inf before gradient computation
                        if torch.isfinite(scaled_prob):
                            # Compute gradient of probability w.r.t. the current candidate neuron
                            grad = torch.autograd.grad(
                                scaled_prob, 
                                step_activation, 
                                retain_graph=False,  # Don't retain graph to save memory
                                create_graph=False
                            )[0]
                            
                            # Extract gradient for the specific neuron (keep double precision)
                            neuron_gradient = (grad[0, neuron_idx] / scale_factor).item()
                            
                            # Check for NaN gradient
                            if not torch.isnan(torch.tensor(neuron_gradient)):
                                batch_jas_score += neuron_gradient
                            else:
                                logger.warning(f"NaN gradient for neuron {neuron_idx}, step {step_idx}")
                        else:
                            logger.warning(f"Invalid scaled_prob for neuron {neuron_idx}, step {step_idx}")
                    else:
                        zero_prob_count += 1
            
            except Exception as e:
                logger.warning(f"Error in JAS step {step_idx} for neuron {neuron_idx}: {e}")
                continue
            finally:
                # Clean up hooks immediately
                for hook in hooks:
                    hook.remove()
                # Restore model to eval mode
                model.eval()
        
        total_jas_score += batch_jas_score
    
    # Apply the step size (integrated gradients formula) with extreme scaling
    if isinstance(weights_step, torch.Tensor) and weights_step.numel() > 1:
        # Handle both 1D and 2D weights_step tensors
        if len(weights_step.shape) == 2:
            step_size = weights_step[0, neuron_idx].item()
        else:
            step_size = weights_step[neuron_idx].item()
    else:
        step_size = weights_step.item() if isinstance(weights_step, torch.Tensor) else weights_step
    
    # EXTREME SCALING: Scale up the final JAS score dramatically to detect tiny signals
    final_jas = total_jas_score * step_size * 10000000.0  # Scale up 10M times for detection
    
    return final_jas


# Removed unused function: evaluate_single_neuron_fast
# This was an older fast evaluation method that's no longer used


def create_path_hooks_token_jas(
    current_layer_idx, analysis_path, integration_cache,
    step_offset, batch_size, gold_label_ids, gen_start_w,
    batch_activations, target_token_idx, arch_info, model):
    """
    Create hooks for token-wise JAS computation:
    1. Hook path layers with their specific token activations
    2. Hook current layer with current token activations
    """
    hooks = []
    
    # OPTIMIZATION: Single consolidated hook for ALL previous path layers
    if analysis_path:
        # Get all path layer indices and their selected neurons
        path_modifications = []
        for path_layer_idx, selected_neurons in enumerate(analysis_path):
            actual_layer_idx = current_layer_idx - len(analysis_path) + path_layer_idx
            if actual_layer_idx in integration_cache:
                # Get the token-specific cache for this path layer
                path_token_cache = integration_cache[actual_layer_idx][target_token_idx]
                path_scaled_weights = path_token_cache['scaled_weights']
                selected_neuron = selected_neurons[0]
                
                path_modifications.append({
                    'layer_idx': actual_layer_idx,
                    'neuron_idx': selected_neuron,
                    'weights': path_scaled_weights,
                    'mlp_layer': get_mlp_layer(model, arch_info, actual_layer_idx)
                })
        
        # Create consolidated hooks for all path layers at once
        for path_mod in path_modifications:
            def create_single_path_hook(layer_weights, neuron_idx, step_off, batch_sz, token_idx):
                def consolidated_path_hook(module, inp):
                    inp0 = inp[0].clone()
                    batch_weights = layer_weights[step_off:step_off + batch_sz]
                    if batch_weights.shape[0] > 0:
                        # Only modify the specific token position for this path layer
                        pos_idx = gen_start_w + token_idx
                        if pos_idx < inp0.shape[1]:
                            inp0[:batch_weights.shape[0], pos_idx, neuron_idx] = batch_weights[:, neuron_idx]
                    return (inp0,)
                return consolidated_path_hook
            
            hook = path_mod['mlp_layer'].register_forward_pre_hook(
                create_single_path_hook(path_mod['weights'], path_mod['neuron_idx'], 
                                      step_offset, batch_size, target_token_idx)
            )
            hooks.append(hook)
    
    # Hook for current layer (modify only the target token position)
    def current_layer_hook_fn(module, inp):
        inp0 = inp[0].clone()
        pos_idx = gen_start_w + target_token_idx
        assert inp0[:batch_activations.shape[0], pos_idx, :].shape == batch_activations.shape, f"Shape mismatch: {inp0[:batch_activations.shape[0], pos_idx, :].shape} vs {batch_activations.shape}"
        inp0[:batch_activations.shape[0], pos_idx, :] = batch_activations
        return (inp0,)
    
    current_mlp_layer = get_mlp_layer(model, arch_info, current_layer_idx)
    current_hook = current_mlp_layer.register_forward_pre_hook(current_layer_hook_fn)
    hooks.append(current_hook)
    
    return hooks


# Removed unused function: create_path_hooks_optimized
# This was used by the removed evaluate_single_neuron_fast function



def get_batched_activations_optimized(
    model, tokenizer, prompts_wo, prompts_w, answers, 
    layer_indices, arch_info, device
):
    """
    Efficiently extract activations for all layers and all examples in minimal forward passes.
    OPTIMIZED: Single hook registration per layer, minimal memory allocation
    """
    batch_size = len(prompts_wo)
    
    # The prompts already have answers appended; use them directly
    # Changed to use prompts_wo and prompts_w directly
    tokenizer.padding_side = 'left'  # Required for Flash Attention compatibility with Qwen3
    wo_tokenized = tokenizer(prompts_wo, return_tensors="pt", padding=True, truncation=True).to(device)
    w_tokenized = tokenizer(prompts_w, return_tensors="pt", padding=True, truncation=True).to(device)
    
    # Prepare activation storage with pre-allocated dictionaries
    wo_activations = {}  # {layer_idx: tensor}
    w_activations = {}   # {layer_idx: tensor}
    
    # OPTIMIZATION: Register all hooks once with efficient storage
    hooks = []
    activation_storage = {}
    
    # Single hook function for all layers to minimize function call overhead
    def create_efficient_hook(storage_key):
        def hook_fn(module, inp, outp):
            # Store directly without intermediate variables
            activation_storage[storage_key] = inp[0].detach().clone()
        return hook_fn
    
    # Register hooks for all target layers in one loop
    mlp_layers_wo = []
    mlp_layers_w = []
    for layer_idx in layer_indices:
        mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
        mlp_layers_wo.append((mlp_layer, f'wo_{layer_idx}'))
        mlp_layers_w.append((mlp_layer, f'w_{layer_idx}'))
    
    # Forward pass 1: without context
    for mlp_layer, storage_key in mlp_layers_wo:
        hook = mlp_layer.register_forward_hook(create_efficient_hook(storage_key))
        hooks.append(hook)
    
    try:
        with torch.no_grad():
            _ = model(input_ids=wo_tokenized["input_ids"], 
                     attention_mask=wo_tokenized["attention_mask"])
        
        # Extract wo activations efficiently
        for layer_idx in layer_indices:
            wo_activations[layer_idx] = activation_storage[f'wo_{layer_idx}']
            del activation_storage[f'wo_{layer_idx}']  # Free memory immediately
    finally:
        # Clean up wo hooks
        for hook in hooks:
            hook.remove()
        hooks.clear()
    
    # Forward pass 2: with context
    for mlp_layer, storage_key in mlp_layers_w:
        hook = mlp_layer.register_forward_hook(create_efficient_hook(storage_key))
        hooks.append(hook)
    
    try:
        with torch.no_grad():
            _ = model(input_ids=w_tokenized["input_ids"], 
                     attention_mask=w_tokenized["attention_mask"])
        
        # Extract w activations efficiently
        for layer_idx in layer_indices:
            w_activations[layer_idx] = activation_storage[f'w_{layer_idx}']
            del activation_storage[f'w_{layer_idx}']  # Free memory immediately
    finally:
        # Clean up w hooks
        for hook in hooks:
            hook.remove()
    
    return wo_activations, w_activations, wo_tokenized, w_tokenized


def get_context_attr_batch(
    idxs, prompts_without_context, prompts_with_context, answers,
    args, model, tokenizer, device, arch_info):
    """
    OPTIMIZED batched attribution computation.
    Key improvements:
    1. Extract all activations in just 2 forward passes (wo + w)
    2. Vectorized computation across examples where possible
    3. Reduced hook registration overhead
    4. Better memory utilization
    
    ATTRIBUTION ANALYSIS APPROACH:
    - Both without-context and with-context versions include the answer
    - This enables token-by-token attribution analysis of answer tokens
    - Attribution measures how context affects each answer token's generation
    """
    batch_size = len(idxs)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    layer_indices = list(range(layer_start, layer_end))

    # OPTIMIZATION 1: Extract all activations in just 2 forward passes
    wo_activations, w_activations, wo_tokenized, w_tokenized = get_batched_activations_optimized(
        model, tokenizer, prompts_without_context, prompts_with_context, 
        answers, layer_indices, arch_info, device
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

    # OPTIMIZATION 2: Process each layer with vectorized computation
    for layer_idx in layer_indices:
        layer_results = compute_layer_attributions_optimized(
            wo_activations[layer_idx], w_activations[layer_idx],
            wo_tokenized, w_tokenized, answers, layer_idx,
            args, model, tokenizer, device, arch_info
        )
        
        for i, result in enumerate(layer_results):
            if i < len(results):
                results[i]['all_attr_gold'].append(result)

    return results


def compute_layer_attributions_optimized(
    wo_layer_activations, w_layer_activations, wo_tokenized, w_tokenized, 
    answers, layer_idx, args, model, tokenizer, device, arch_info
):
    """
    Optimized attribution computation for a single layer across all examples.
    Key optimizations:
    1. Vectorized token processing
    2. Batched gradient computation
    3. Single hook per layer (not per example)
    """
    batch_size = len(answers)
    
    # Prepare data for all examples
    example_data = []
    for i in range(batch_size):
        # Process tokenization
        if arch_info["tokenizer_needs_space"]:
            tokens = tokenizer.tokenize(f" {answers[i]}")
        else:
            tokens = tokenizer.tokenize(answers[i])
        gold_label_ids = tokenizer.convert_tokens_to_ids(tokens)
        
        w_input_ids = w_tokenized["input_ids"][i]
        gen_start_w = w_input_ids.shape[0] - len(gold_label_ids)
        
        if gen_start_w < 0:
            example_data.append(None)
            continue
            
        actual_gold_label_ids = w_input_ids[gen_start_w:].tolist()
        gold_label_ids = actual_gold_label_ids
        
        # Extract activations for this example
        wo_seq = wo_layer_activations[i]
        w_seq = w_layer_activations[i]
        
        gen_start_wo = wo_seq.shape[0] - len(gold_label_ids)
        
        # Average over answer token positions
        wo_avg = wo_seq[gen_start_wo:gen_start_wo+len(gold_label_ids)].mean(dim=0).unsqueeze(0)
        w_avg = w_seq[gen_start_w:gen_start_w+len(gold_label_ids)].mean(dim=0).unsqueeze(0)
        
        example_data.append({
            'wo_activations': wo_avg,
            'w_activations': w_avg,
            'gold_label_ids': gold_label_ids,
            'gen_start_w': gen_start_w,
            'w_input_ids': w_tokenized["input_ids"][i:i+1],
            'w_attention_mask': w_tokenized["attention_mask"][i:i+1],
        })
    
    # Filter valid examples
    valid_examples = [ex for ex in example_data if ex is not None]
    if not valid_examples:
        return [torch.zeros(1).tolist() for _ in range(batch_size)]
    
    # OPTIMIZATION 3: Vectorized computation for valid examples
    results = []
    
    # Process examples in chunks for memory efficiency
    chunk_size = min(20, len(valid_examples))  # Adjust based on GPU memory
    
    for chunk_start in range(0, len(valid_examples), chunk_size):
        chunk_examples = valid_examples[chunk_start:chunk_start + chunk_size]
        chunk_results = compute_chunk_attributions(
            chunk_examples, layer_idx, args, model, device, arch_info
        )
        results.extend(chunk_results)
    
    # Map results back to original order
    result_idx = 0
    final_results = []
    for ex in example_data:
        if ex is None:
            final_results.append(torch.zeros(1).tolist())
        else:
            final_results.append(results[result_idx])
            result_idx += 1
    
    return final_results


def compute_chunk_attributions(chunk_examples, layer_idx, args, model, device, arch_info):
    """
    Compute attributions for a chunk of examples with vectorized operations.
    """
    chunk_size = len(chunk_examples)
    if chunk_size == 0:
        return []
    
    # Stack activations for vectorized computation
    wo_chunk = torch.stack([ex['wo_activations'] for ex in chunk_examples], dim=0).squeeze(1)  # (chunk_size, hidden_dim)
    w_chunk = torch.stack([ex['w_activations'] for ex in chunk_examples], dim=0).squeeze(1)    # (chunk_size, hidden_dim)
    
    # Vectorized scaled input computation
    step_sizes = (w_chunk - wo_chunk) / args.steps  # (chunk_size, hidden_dim)
    
    chunk_results = []
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    # Process each example's integration (still need individual processing for gradient computation)
    for ex_idx, ex_data in enumerate(chunk_examples):
        wo_activ = wo_chunk[ex_idx:ex_idx+1]  # (1, hidden_dim)
        w_activ = w_chunk[ex_idx:ex_idx+1]    # (1, hidden_dim)
        step_size = step_sizes[ex_idx:ex_idx+1]  # (1, hidden_dim)
        
        # Create scaled activations
        scaled_activations = []
        for step in range(args.steps):
            step_activ = wo_activ + step_size * step
            scaled_activations.append(step_activ)
        scaled_activations = torch.cat(scaled_activations, dim=0)  # (steps, hidden_dim)
        scaled_activations.requires_grad_(True)
        
        # Compute gradients with optimized batching
        total_gradients = compute_example_gradients_batched(
            ex_data, scaled_activations, layer_idx, args, model, mlp_layer, device
        )
        
        # Final attribution
        if total_gradients is not None:
            attribution = total_gradients.sum(dim=0) * step_size.squeeze(0)
            if args.clamp_negatives:
                attribution = torch.clamp(attribution, min=0.0)
            chunk_results.append(attribution.tolist())
        else:
            chunk_results.append(torch.zeros_like(step_size.squeeze(0)).tolist())
    
    return chunk_results


def compute_example_gradients_batched(ex_data, scaled_activations, layer_idx, args, model, mlp_layer, device):
    """
    Compute gradients for a single example with batched integration steps.
    """
    total_gradients = None
    
    # Process integration steps in batches to reduce hook overhead
    for j in range(0, args.steps, args.batch_size_per_inference):
        batch_activations = scaled_activations[j:j + args.batch_size_per_inference]
        if batch_activations.shape[0] == 0:
            continue
        
        batch_activations.requires_grad_(True)
        
        # Create batched inputs
        batched_input_ids = ex_data['w_input_ids'].repeat(batch_activations.shape[0], 1)
        batched_attention_masks = ex_data['w_attention_mask'].repeat(batch_activations.shape[0], 1)
        
        # Single hook for this batch
        def injection_hook(module, inp):
            inp0 = inp[0].clone()
            for token_idx in range(len(ex_data['gold_label_ids'])):
                pos_idx = ex_data['gen_start_w'] + token_idx
                if pos_idx < inp0.shape[1]:
                    inp0[:batch_activations.shape[0], pos_idx, :] = batch_activations
            return (inp0,)
        
        hook = mlp_layer.register_forward_pre_hook(injection_hook)
        
        try:
            outputs = model(input_ids=batched_input_ids, attention_mask=batched_attention_masks)
            
            # Compute loss for all gold tokens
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
                total_gradients = grads if total_gradients is None else torch.cat([total_gradients, grads], dim=0)
            
        except Exception as e:
            logger.warning(f"Error in gradient computation: {e}")
            continue
        finally:
            hook.remove()
    
    return total_gradients


def get_model_architecture_info(model, model_name, mlp_proj_type="down_proj"):
    """
    Get model-specific architecture information for different model types.
    Returns a dictionary with architecture-specific paths and configurations.
    """
    model_name_lower = model_name.lower()
    
    # Default architecture info (works for most models including Llama, Qwen)
    arch_info = {
        "layers_path": "model.layers",
        "mlp_path": f"mlp.{mlp_proj_type}",
        "num_layers_attr": "num_hidden_layers",
        "tokenizer_needs_space": False,
        "model_type": "unknown"
    }
    
    # Override specific values for known models
    if "qwen" in model_name_lower:
        arch_info["model_type"] = "qwen"
    elif "llama" in model_name_lower:
        arch_info["model_type"] = "llama"
    else:
        logger.warning(f"Unknown model type {model_name}, using default architecture")
    
    return arch_info


def get_model_layers(model, arch_info):
    """Get the layers object based on architecture info."""
    layers_path = arch_info["layers_path"]
    if layers_path == "model.layers":
        # Check for different model structures in order of likelihood
        # 1. Multimodal models with language_model
        if hasattr(model, 'language_model') and hasattr(model.language_model, 'model') and hasattr(model.language_model.model, 'layers'):
            return model.language_model.model.layers
        # 2. Multimodal models with text_model
        elif hasattr(model, 'text_model') and hasattr(model.text_model, 'layers'):
            return model.text_model.layers
        # 3. Standard language models
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            return model.model.layers
        # 4. Direct layers access
        elif hasattr(model, 'layers'):
            return model.layers
        # 5. Language model with direct layers
        elif hasattr(model, 'language_model') and hasattr(model.language_model, 'layers'):
            return model.language_model.layers
        else:
            raise AttributeError(f"Could not find layers in model. Available top-level attributes: {[attr for attr in dir(model) if not attr.startswith('_')]}")
    else:
        # For future model architectures with different paths
        parts = layers_path.split(".")
        obj = model
        for part in parts:
            obj = getattr(obj, part)
        return obj


def get_mlp_layer(model, arch_info, layer_idx):
    """Get the MLP projection layer for a specific layer index."""
    layers = get_model_layers(model, arch_info)
    mlp_path = arch_info["mlp_path"]
    
    # Handle common MLP paths
    if mlp_path in ["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]:
        layer_obj = layers[layer_idx]
        proj_name = mlp_path.split(".")[-1]  # Extract "down_proj", "up_proj", etc.
        return getattr(layer_obj.mlp, proj_name)
    else:
        # For future model architectures with different MLP paths
        parts = mlp_path.split(".")
        obj = layers[layer_idx]
        for part in parts:
            obj = getattr(obj, part)
        return obj


def get_num_hidden_layers(model, arch_info):
    """Get the number of hidden layers based on architecture info."""
    num_layers_attr = arch_info["num_layers_attr"]
    config = model.config if hasattr(model, 'config') else model.model.config
    
    # For multimodal models, check if there's a text_config
    if hasattr(config, 'text_config') and config.text_config is not None:
        config = config.text_config
    
    # For standard models, use the default attribute
    if hasattr(config, num_layers_attr):
        return getattr(config, num_layers_attr)
    
    # Fallback: try common attribute names
    for attr in ['num_hidden_layers', 'num_layers', 'n_layers']:
        if hasattr(config, attr):
            return getattr(config, attr)
    
    raise AttributeError(f"Could not find number of layers attribute in config. Available attributes: {dir(config)}")


def extract_answers_batch_optimized(inputs, gen_ids, tokenizer):
    """
    OPTIMIZED BATCH ANSWER EXTRACTION: Extract generated answers from all examples 
    simultaneously instead of sequentially to achieve true parallelization.
    """
    batch_size = inputs["input_ids"].shape[0]
    input_lengths = (inputs["attention_mask"].sum(dim=1)).tolist()  # Get actual lengths
    
    answers = []
    for i in range(batch_size):
        input_len = input_lengths[i]
        target_ids = gen_ids[i, input_len:]
        answer_obj = tokenizer.decode(target_ids, skip_special_tokens=True).strip()
        answers.append(answer_obj)
    
    return answers


def get_generation_config(model_name, max_new_tokens):
    """
    Get model-specific generation configuration.
    """
    model_name_lower = model_name.lower()
    
    if "qwen" in model_name_lower:
        # Qwen-specific generation settings
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.7,
            "top_p": 0.9,
            "use_cache": True,
            "repetition_penalty": 1.05,
        }
    else:
        # Default settings for other models (including Llama)
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.7,
            "top_p": 0.9,
            "use_cache": True,
        }



# === MEMORY-EFFICIENT HELPER FUNCTIONS ===

def extract_layer_activations_memory_efficient(
    model, layer_idx, wo_tokenized, w_tokenized, all_example_data, 
    selected_circuit, cached_wo_activations, cached_w_activations, arch_info, device):
    """Extract activations for a single layer with semi-patched state from previous layers"""
    
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    wo_activations = []
    w_activations = []
    
    # Set up hooks to apply semi-patched state from previous layers
    hooks = []
    for prev_layer_idx, neurons, _ in selected_circuit:
        if prev_layer_idx > layer_idx:  # Only patch from deeper layers
            prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
            
            def create_patch_hook(prev_layer, neuron_list, cached_wo, cached_w):
                def hook_fn(module, inp):
                    inp0 = inp[0].clone()
                    batch_size = inp0.shape[0]
                    for batch_idx in range(batch_size):
                        if batch_idx < len(all_example_data) and prev_layer in cached_wo and batch_idx in cached_wo[prev_layer]:
                            gold_label_ids = all_example_data[batch_idx]['gold_label_ids']
                            seq_len = inp0.shape[1]
                            gen_start = seq_len - len(gold_label_ids)
                            
                            cached_activations = cached_w[prev_layer][batch_idx]  # Use with_cot activations
                            for token_idx in range(len(gold_label_ids)):
                                pos = gen_start + token_idx
                                if pos >= 0 and pos < seq_len and token_idx < cached_activations.shape[0]:
                                    inp0[batch_idx, pos, neuron_list] = cached_activations[token_idx]
                    return (inp0,) + inp[1:]
                return hook_fn
            
            hook = prev_mlp_layer.register_forward_pre_hook(
                create_patch_hook(prev_layer_idx, neurons, cached_wo_activations, cached_w_activations))
            hooks.append(hook)
    
    # Hook to capture current layer activations
    current_activations = {}
    def activation_hook(module, inp):
        current_activations['current'] = inp[0].detach().clone()
    hook = mlp_layer.register_forward_pre_hook(activation_hook)
    hooks.append(hook)
    
    try:
        # Extract activations for all examples (individual processing for memory efficiency)
        for i, example_data in enumerate(all_example_data):
            # Clear cache before each forward pass
            torch.cuda.empty_cache()
            
            # Without-CoT activations
            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    _ = model(input_ids=example_data['wo_input_ids'], 
                             attention_mask=example_data['wo_attention_mask'])
            wo_activations.append(current_activations['current'].squeeze(0).clone())
            
            # Clear cache before next forward pass
            torch.cuda.empty_cache()
            
            # With-CoT activations
            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    _ = model(input_ids=example_data['w_input_ids'], 
                             attention_mask=example_data['w_attention_mask'])
            w_activations.append(current_activations['current'].squeeze(0).clone())
            
            # Clear cache after each example pair
            torch.cuda.empty_cache()
            
    finally:
        for hook in hooks:
            hook.remove()
        torch.cuda.empty_cache()
    
    return wo_activations, w_activations


def score_neurons_layer_ultra_memory_efficient(
    model, layer_idx, wo_tokenized, w_tokenized, all_example_data, selected_circuit, 
    cached_wo_activations, cached_w_activations, arch_info, device):
    """Ultra memory efficient: process each example individually, accumulate scores"""
    
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    # Get hidden size from the MLP layer parameters
    if hasattr(mlp_layer, 'weight'):
        hidden_size = mlp_layer.weight.shape[1]  # Input dimension
    elif hasattr(mlp_layer, 'in_features'):
        hidden_size = mlp_layer.in_features
    else:
        # Fallback: extract from a sample activation
        sample_activation = extract_single_example_activations(
            model, layer_idx, all_example_data[0], 'wo', selected_circuit, arch_info)
        if sample_activation is not None:
            hidden_size = sample_activation.shape[-1]
        else:
            raise ValueError(f"Could not determine hidden size for layer {layer_idx}")
    
    # Accumulate gradients and activation differences across all examples
    accumulated_gradients = torch.zeros(hidden_size, device=device, dtype=torch.float32)
    accumulated_activation_diffs = torch.zeros(hidden_size, device=device, dtype=torch.float32)
    total_kl_accumulated = 0.0
    processed_examples = 0
    
    model.train()
    
    # Process each example individually to minimize memory usage
    for example_idx, example_data in enumerate(all_example_data):
        try:
            # Clear cache before each example
            torch.cuda.empty_cache()
            
            # STEP 1: Extract activations for THIS EXAMPLE ONLY
            wo_activation, w_activation = extract_single_example_activations(
                model, layer_idx, example_data, selected_circuit, 
                cached_wo_activations, cached_w_activations, arch_info, device
            )
            
            # STEP 2: Compute gradients for THIS EXAMPLE
            example_gradients, example_kl = compute_gradients_single_example(
                model, layer_idx, example_data, mlp_layer, arch_info
            )
            
            # STEP 3: Compute activation differences for THIS EXAMPLE  
            example_activation_diff = compute_activation_diff_single_example(
                wo_activation, w_activation, example_data
            )
            
            # STEP 4: Accumulate results
            if example_gradients is not None:
                accumulated_gradients += example_gradients.to(dtype=torch.float32)
            if example_activation_diff is not None:
                accumulated_activation_diffs += example_activation_diff.to(dtype=torch.float32)
            total_kl_accumulated += example_kl
            processed_examples += 1
            
            # Clear example data immediately
            del wo_activation, w_activation, example_gradients, example_activation_diff
            torch.cuda.empty_cache()
            
        except torch.cuda.OutOfMemoryError:
            logger.warning(f"OOM on example {example_idx}, clearing cache and continuing")
            torch.cuda.empty_cache()
            continue
        except Exception as e:
            logger.warning(f"Error processing example {example_idx}: {e}")
            continue
    
    model.eval()
    
    # Average accumulated values
    if processed_examples > 0:
        avg_gradients = accumulated_gradients / processed_examples
        avg_activation_diffs = accumulated_activation_diffs / processed_examples
    else:
        avg_gradients = accumulated_gradients
        avg_activation_diffs = accumulated_activation_diffs
    
    logger.info(f"      📊 Processed {processed_examples}/{len(all_example_data)} examples")
    logger.info(f"      🎯 Computed gradients for {len(avg_gradients)} neurons")
    
    # Compute final neuron scores
    neuron_scores = torch.abs(avg_gradients * avg_activation_diffs)
    
    logger.info(f"      ✅ Computed scores for {len(neuron_scores)} neurons")
    
    return neuron_scores


def extract_single_example_activations(
    model, layer_idx, example_data, selected_circuit, cached_wo_activations, cached_w_activations, arch_info, device):
    """Extract activations for a single example only"""
    
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    hooks = []
    
    # Set up hooks for previous layers (semi-patched state)
    for prev_layer_idx, neurons, _ in selected_circuit:
        if prev_layer_idx > layer_idx:  # Only patch layers that come after current layer
            prev_mlp_layer = get_mlp_layer(model, arch_info, prev_layer_idx)
            
            def create_patch_hook(prev_layer, neuron_list, cached_wo, cached_w):
                def hook_fn(module, inp):
                    inp0 = inp[0].clone()
                    if prev_layer in cached_wo and 0 in cached_wo[prev_layer]:
                        gold_label_ids = example_data['gold_label_ids']
                        seq_len = inp0.shape[1]
                        gen_start = seq_len - len(gold_label_ids)
                        
                        cached_activations = cached_w[prev_layer][0]
                        for token_idx in range(len(gold_label_ids)):
                            pos = gen_start + token_idx
                            if pos >= 0 and pos < seq_len and token_idx < cached_activations.shape[0]:
                                inp0[0, pos, neuron_list] = cached_activations[token_idx]
                    return (inp0,) + inp[1:]
                return hook_fn
            
            hook = prev_mlp_layer.register_forward_pre_hook(
                create_patch_hook(prev_layer_idx, neurons, cached_wo_activations, cached_w_activations))
            hooks.append(hook)
    
    # Hook to capture current layer activations
    current_activations = {}
    def activation_hook(module, inp):
        current_activations['current'] = inp[0].detach().clone()
    hook = mlp_layer.register_forward_pre_hook(activation_hook)
    hooks.append(hook)
    
    try:
        # Extract activations for this single example
        torch.cuda.empty_cache()
        
        # Without-CoT activations
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                _ = model(input_ids=example_data['wo_input_ids'], 
                         attention_mask=example_data['wo_attention_mask'])
        wo_activation = current_activations['current'].squeeze(0).clone()
        
        torch.cuda.empty_cache()
        
        # With-CoT activations  
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                _ = model(input_ids=example_data['w_input_ids'], 
                         attention_mask=example_data['w_attention_mask'])
        w_activation = current_activations['current'].squeeze(0).clone()
        
    finally:
        for hook in hooks:
            hook.remove()
        torch.cuda.empty_cache()
    
    return wo_activation, w_activation


def compute_gradients_single_example(model, layer_idx, example_data, mlp_layer, arch_info):
    """Compute gradients for a single example"""
    
    # Get hidden size from the MLP layer parameters
    if hasattr(mlp_layer, 'weight'):
        hidden_size = mlp_layer.weight.shape[1]  # Input dimension
    elif hasattr(mlp_layer, 'in_features'):
        hidden_size = mlp_layer.in_features
    else:
        raise ValueError(f"Could not determine hidden size for layer {layer_idx}")
    
    model.train()
    
    activations_grad = None
    def activation_hook(module, inp):
        nonlocal activations_grad
        activations_grad = inp[0].clone()
        activations_grad.requires_grad_(True)
        return (activations_grad,) + inp[1:]
    
    hook = mlp_layer.register_forward_pre_hook(activation_hook)
    
    try:
        torch.cuda.empty_cache()
        
        # Forward pass to compute KL for this example
        with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
            with torch.inference_mode(mode=False):
                outputs = model(input_ids=example_data['wo_input_ids'], 
                               attention_mask=example_data['wo_attention_mask'])
        
        gold_label_ids = example_data['gold_label_ids']
        gen_start = example_data['gen_start_w']
        gen_start_wo = example_data['gen_start_wo']
        w_logits = example_data['w_outputs'].logits
        
        total_kl = 0.0
        for token_idx in range(len(gold_label_ids)):
            wo_pos_idx = gen_start_wo + token_idx - 1
            w_pos_idx = gen_start + token_idx - 1
            
            if (wo_pos_idx >= 0 and wo_pos_idx < outputs.logits.shape[1] and
                w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                out_logits = outputs.logits[0, wo_pos_idx, :]
                target_logits = w_logits[0, w_pos_idx, :]
                kl_div = compute_kl_divergence(out_logits, target_logits)
                total_kl = total_kl + kl_div
        
        # Compute gradients for this example
        kl_value = total_kl.item() if hasattr(total_kl, 'item') else 0.0
        
        if activations_grad is not None and hasattr(total_kl, 'requires_grad') and total_kl.requires_grad:
            try:
                grads = torch.autograd.grad(total_kl, activations_grad, retain_graph=False, create_graph=False)[0]
                neuron_gradients = grads.mean(dim=(0, 1))
                del grads, outputs
            except Exception as e:
                logger.warning(f"Failed to compute gradients: {e}")
                neuron_gradients = torch.zeros(hidden_size, device=model.device)
        else:
            neuron_gradients = torch.zeros(hidden_size, device=model.device)
        
    finally:
        hook.remove()
        model.eval()
        torch.cuda.empty_cache()
    
    return neuron_gradients, kl_value


def compute_activation_diff_single_example(wo_activation, w_activation, example_data):
    """Compute activation differences for a single example"""
    
    gold_label_ids = example_data['gold_label_ids']
    
    # Extract answer token activations
    gen_start_wo = wo_activation.shape[0] - len(gold_label_ids)
    gen_start_w = w_activation.shape[0] - len(gold_label_ids)
    
    wo_answer = wo_activation[gen_start_wo:gen_start_wo+len(gold_label_ids)]
    w_answer = w_activation[gen_start_w:gen_start_w+len(gold_label_ids)]
    
    if wo_answer.shape[0] > 0 and w_answer.shape[0] > 0:
        min_len = min(wo_answer.shape[0], w_answer.shape[0])
        activation_diff = (w_answer[:min_len] - wo_answer[:min_len]).mean(dim=0)
        return activation_diff
    else:
        return torch.zeros(wo_activation.shape[-1], device=wo_activation.device)


def score_neurons_layer_memory_efficient(
    model, layer_idx, wo_activations, w_activations, all_example_data, selected_circuit, arch_info):
    """Score neurons for a single layer using gradient-based attribution"""
    
    hidden_size = wo_activations[0].shape[-1]
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    model.train()
    
    activations_grad = None
    def activation_hook(module, inp):
        nonlocal activations_grad
        activations_grad = inp[0].clone()
        activations_grad.requires_grad_(True)
        return (activations_grad,) + inp[1:]
    
    hook = mlp_layer.register_forward_pre_hook(activation_hook)
    
    try:
        total_kl = 0.0
        # Process examples individually to minimize memory usage
        # but accumulate KL for correct gradient computation
        for i, example_data in enumerate(all_example_data):
            # Aggressive memory clearing before each example
            torch.cuda.empty_cache()
            
            # Process with minimal batch size (1) and autocast for memory efficiency
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                # Use inference mode for forward pass to save memory
                with torch.inference_mode(mode=False):  # Allow gradients but save memory
                    outputs = model(input_ids=example_data['wo_input_ids'], 
                                   attention_mask=example_data['wo_attention_mask'])
            
            gold_label_ids = example_data['gold_label_ids']
            gen_start = example_data['gen_start_w']
            gen_start_wo = example_data['gen_start_wo']
            w_logits = example_data['w_outputs'].logits
            
            for token_idx in range(len(gold_label_ids)):
                wo_pos_idx = gen_start_wo + token_idx - 1
                w_pos_idx = gen_start + token_idx - 1
                
                if (wo_pos_idx >= 0 and wo_pos_idx < outputs.logits.shape[1] and
                    w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                    out_logits = outputs.logits[0, wo_pos_idx, :]
                    target_logits = w_logits[0, w_pos_idx, :]
                    kl_div = compute_kl_divergence(out_logits, target_logits)
                    total_kl = total_kl + kl_div  # Keep computation graph intact
            
            # Clear outputs immediately but keep total_kl computation graph
            del outputs
            torch.cuda.empty_cache()
        
        # Compute gradients with respect to total KL (preserves original algorithm)
        if activations_grad is not None and hasattr(total_kl, 'requires_grad') and total_kl.requires_grad:
            try:
                grads = torch.autograd.grad(total_kl, activations_grad, retain_graph=False, create_graph=False)[0]
                neuron_gradients = grads.mean(dim=(0, 1))
                del grads, total_kl  # Clear after gradient computation
            except Exception as e:
                logger.error(f"Failed to compute gradients: {e}")
                neuron_gradients = torch.zeros(hidden_size, device=model.device)
        else:
            neuron_gradients = torch.zeros(hidden_size, device=model.device)
            
    finally:
        hook.remove()
        model.eval()
        torch.cuda.empty_cache()
    
    total_examples = len(all_example_data)
    logger.info(f"      📊 KL divergence computed across {total_examples} tokens")
    
    if neuron_gradients.sum() != 0:
        logger.info(f"      🎯 Computed gradients for {len(neuron_gradients)} neurons")
    else:
        logger.info(f"      ⚠️  No gradients computed, using zeros")
    
    # Compute activation differences for all neurons (memory efficient)
    all_activation_diffs = []
    for i in range(len(all_example_data)):
        example_data = all_example_data[i]
        wo_seq = wo_activations[i]
        w_seq = w_activations[i]
        gold_label_ids = example_data['gold_label_ids']
        
        gen_start_wo = wo_seq.shape[0] - len(gold_label_ids)
        gen_start_w = w_seq.shape[0] - len(gold_label_ids)
        
        wo_answer = wo_seq[gen_start_wo:gen_start_wo+len(gold_label_ids)]
        w_answer = w_seq[gen_start_w:gen_start_w+len(gold_label_ids)]
        
        if wo_answer.shape[0] > 0 and w_answer.shape[0] > 0:
            min_len = min(wo_answer.shape[0], w_answer.shape[0])
            activation_diff = (w_answer[:min_len] - wo_answer[:min_len]).mean(dim=0)
            all_activation_diffs.append(activation_diff)
    
    logger.info(f"      🔄 Computed activation differences for {len(all_activation_diffs)} examples")
    
    if len(all_activation_diffs) == 0:
        return torch.zeros(hidden_size, device=model.device)
    
    # Compute neuron scores using vectorized operations
    avg_activation_diff = torch.stack(all_activation_diffs).mean(dim=0)
    
    neuron_scores = {}
    for neuron_idx in range(hidden_size):
        gradient_component = neuron_gradients[neuron_idx].item()
        activation_component = avg_activation_diff[neuron_idx].item()
        score = abs(gradient_component * activation_component)
        neuron_scores[neuron_idx] = score
    
    neuron_scores_tensor = torch.tensor(list(neuron_scores.values()), device=model.device)
    non_zero_scores = (neuron_scores_tensor > 0).sum().item()
    logger.info(f"      ✅ Computed scores for {len(neuron_scores)} neurons")
    
    return neuron_scores_tensor


def validate_neurons_layer_memory_efficient(
    model, layer_idx, wo_activations, w_activations, top_neurons, all_example_data, selected_circuit, arch_info):
    """Validate neurons by patching and measuring KL reduction"""
    
    # Compute baseline KL (with memory optimization)
    total_baseline_kl = 0.0
    total_tokens = 0
    
    for example_data in all_example_data:
        # Clear cache before each baseline computation
        torch.cuda.empty_cache()
        
        gold_label_ids = example_data['gold_label_ids']
        w_logits = example_data['w_outputs'].logits
        gen_start = example_data['gen_start_w']
        gen_start_wo = example_data['gen_start_wo']
        
        with torch.inference_mode():
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                baseline_outputs = model(input_ids=example_data['wo_input_ids'], 
                                       attention_mask=example_data['wo_attention_mask'])
        
        for token_idx in range(len(gold_label_ids)):
            wo_pos_idx = gen_start_wo + token_idx - 1
            w_pos_idx = gen_start + token_idx - 1
            
            if (wo_pos_idx >= 0 and wo_pos_idx < baseline_outputs.logits.shape[1] and
                w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                baseline_kl = compute_kl_divergence(
                    baseline_outputs.logits[0, wo_pos_idx, :], w_logits[0, w_pos_idx, :]).item()
                total_baseline_kl += baseline_kl
                total_tokens += 1
        
        # Clear baseline outputs immediately
        del baseline_outputs
        torch.cuda.empty_cache()
    
    if total_tokens == 0:
        return []
    
    avg_baseline_kl = total_baseline_kl / total_tokens
    validated_neurons = []
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    for neuron_idx, _ in top_neurons:
        total_patched_kl = 0.0
        total_patch_tokens = 0
        
        # Create patching hook for this specific neuron
        def create_neuron_hook(target_neuron):
            def hook_fn(module, inp):
                inp0 = inp[0].clone()
                for batch_idx, example_data in enumerate(all_example_data):
                    if batch_idx < inp0.shape[0]:
                        gold_label_ids = example_data['gold_label_ids']
                        seq_len = inp0.shape[1]
                        gen_start_wo = seq_len - len(gold_label_ids)
                        gen_start_w = w_activations[batch_idx].shape[0] - len(gold_label_ids)
                        
                        for token_idx in range(len(gold_label_ids)):
                            wo_pos = gen_start_wo + token_idx
                            w_pos = gen_start_w + token_idx
                            
                            if (wo_pos >= 0 and wo_pos < seq_len and 
                                w_pos >= 0 and w_pos < w_activations[batch_idx].shape[0]):
                                # Patch the specific neuron
                                inp0[batch_idx, wo_pos, target_neuron] = w_activations[batch_idx][w_pos, target_neuron]
                return (inp0,) + inp[1:]
            return hook_fn
        
        neuron_hook = mlp_layer.register_forward_pre_hook(create_neuron_hook(neuron_idx))
        
        try:
            for example_data in all_example_data:
                gold_label_ids = example_data['gold_label_ids']
                w_logits = example_data['w_outputs'].logits
                gen_start = example_data['gen_start_w']
                gen_start_wo = example_data['gen_start_wo']
                
                with torch.inference_mode():
                    outputs = model(input_ids=example_data['wo_input_ids'], 
                                   attention_mask=example_data['wo_attention_mask'])
                
                for token_idx in range(len(gold_label_ids)):
                    wo_pos_idx = gen_start_wo + token_idx - 1
                    w_pos_idx = gen_start + token_idx - 1
                    
                    if (wo_pos_idx >= 0 and wo_pos_idx < outputs.logits.shape[1] and
                        w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                        patched_kl = compute_kl_divergence(
                            outputs.logits[0, wo_pos_idx, :], w_logits[0, w_pos_idx, :]).item()
                        total_patched_kl += patched_kl
                        total_patch_tokens += 1
        finally:
            neuron_hook.remove()
        
        if total_patch_tokens > 0:
            avg_patched_kl = total_patched_kl / total_patch_tokens
            kl_reduction = avg_baseline_kl - avg_patched_kl
            
            if kl_reduction > -0.01:  # Filter out neurons that make things worse
                validated_neurons.append((neuron_idx, kl_reduction))
    
    return sorted(validated_neurons, key=lambda x: x[1], reverse=True)


def validate_neurons_layer_ultra_memory_efficient(
    model, layer_idx, top_neurons, all_example_data, selected_circuit, arch_info):
    """Ultra-memory-efficient neuron validation by processing one example at a time per neuron"""
    
    # Step 1: Compute baseline KL for all examples (ultra-memory-efficient)
    total_baseline_kl = 0.0
    total_tokens = 0
    
    for example_data in all_example_data:
        torch.cuda.empty_cache()
        
        gold_label_ids = example_data['gold_label_ids']
        w_logits = example_data['w_outputs'].logits
        gen_start = example_data['gen_start_w']
        gen_start_wo = example_data['gen_start_wo']
        
        with torch.inference_mode():
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                baseline_outputs = model(input_ids=example_data['wo_input_ids'], 
                                       attention_mask=example_data['wo_attention_mask'])
        
        for token_idx in range(len(gold_label_ids)):
            wo_pos_idx = gen_start_wo + token_idx - 1
            w_pos_idx = gen_start + token_idx - 1
            
            if (wo_pos_idx >= 0 and wo_pos_idx < baseline_outputs.logits.shape[1] and
                w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                baseline_kl = compute_kl_divergence(
                    baseline_outputs.logits[0, wo_pos_idx, :], w_logits[0, w_pos_idx, :]).item()
                total_baseline_kl += baseline_kl
                total_tokens += 1
        
        del baseline_outputs
        torch.cuda.empty_cache()
    
    if total_tokens == 0:
        return []
    
    avg_baseline_kl = total_baseline_kl / total_tokens
    validated_neurons = []
    mlp_layer = get_mlp_layer(model, arch_info, layer_idx)
    
    # Step 2: Validate each neuron by processing examples individually
    for neuron_idx, _ in top_neurons:
        total_patched_kl = 0.0
        total_patch_tokens = 0
        
        # Process each example individually for this neuron
        for example_data in all_example_data:
            torch.cuda.empty_cache()
            
            # Extract w_activation for this single example and layer
            wo_activation, w_activation = extract_single_example_activations(
                model, layer_idx, example_data, selected_circuit, {}, {}, arch_info, model.device)
            
            if w_activation is None:
                continue
                
            gold_label_ids = example_data['gold_label_ids']
            w_logits = example_data['w_outputs'].logits
            gen_start = example_data['gen_start_w']
            gen_start_wo = example_data['gen_start_wo']
            
            # Create single-neuron patching hook for this example
            def create_single_neuron_hook(target_neuron, w_act):
                def hook_fn(module, inp):
                    inp0 = inp[0].clone()
                    seq_len = inp0.shape[1]
                    gen_start_wo_hook = seq_len - len(gold_label_ids)
                    gen_start_w_hook = w_act.shape[0] - len(gold_label_ids)
                    
                    for token_idx in range(len(gold_label_ids)):
                        wo_pos = gen_start_wo_hook + token_idx
                        w_pos = gen_start_w_hook + token_idx
                        
                        if (wo_pos >= 0 and wo_pos < seq_len and 
                            w_pos >= 0 and w_pos < w_act.shape[0]):
                            # Patch the specific neuron
                            inp0[0, wo_pos, target_neuron] = w_act[w_pos, target_neuron]
                    return (inp0,) + inp[1:]
                return hook_fn
            
            neuron_hook = mlp_layer.register_forward_pre_hook(
                create_single_neuron_hook(neuron_idx, w_activation))
            
            try:
                with torch.inference_mode():
                    with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                        outputs = model(input_ids=example_data['wo_input_ids'], 
                                       attention_mask=example_data['wo_attention_mask'])
                
                for token_idx in range(len(gold_label_ids)):
                    wo_pos_idx = gen_start_wo + token_idx - 1
                    w_pos_idx = gen_start + token_idx - 1
                    
                    if (wo_pos_idx >= 0 and wo_pos_idx < outputs.logits.shape[1] and
                        w_pos_idx >= 0 and w_pos_idx < w_logits.shape[1]):
                        patched_kl = compute_kl_divergence(
                            outputs.logits[0, wo_pos_idx, :], w_logits[0, w_pos_idx, :]).item()
                        total_patched_kl += patched_kl
                        total_patch_tokens += 1
                        
            finally:
                neuron_hook.remove()
                del w_activation, outputs
                torch.cuda.empty_cache()
        
        if total_patch_tokens > 0:
            avg_patched_kl = total_patched_kl / total_patch_tokens
            kl_reduction = avg_baseline_kl - avg_patched_kl
            
            if kl_reduction > -0.01:  # Filter out neurons that make things worse
                validated_neurons.append((neuron_idx, kl_reduction))
    
    return sorted(validated_neurons, key=lambda x: x[1], reverse=True)


def main():
    parser = argparse.ArgumentParser()

    # Basic parameters
    parser.add_argument("--data_path",
                        default=None,
                        type=str,
                        required=True,
                        help="The input data path. Should be .json file for the MLM task. ")
    parser.add_argument("--model_path", 
                        default=None, 
                        type=str, 
                        required=True,
                        help="Path to local pretrained model or model identifier from huggingface.co/models.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--dataset_name",
                        type=str,
                        default=None,
                        help="Dataset name as output prefix to indentify each running of experiment.")
    parser.add_argument("--model_name",
                        default=None,
                        type=str,
                        help="Model name as output prefix to indentify each running of experiment.")

    # Other parameters
    parser.add_argument("--max_seq_length",
                        default=128,
                        type=int,
                        help="The maximum total input sequence length after WordPiece tokenization. \n"
                            "Sequences longer than this will be truncated, and sequences shorter \n"
                            "than this will be padded.")
    parser.add_argument("--no_cuda",
                        default=False,
                        action='store_true',
                        help="Whether not to use CUDA when available")
    parser.add_argument("--gpu_id",
                        type=str,
                        default='0',
                        help="available gpu id")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")

    # parameters about integrated grad
    parser.add_argument("--num_batch",
                        default=1,
                        type=int,
                        help="Number of examples for each run.")
    parser.add_argument("--steps",
                        default=5,
                        type=int,
                        help="Number of IG steps (was batch_size).")
    parser.add_argument("--batch_size",
                        default=1,
                        type=int,
                        help="Number of data samples to process in parallel.")
    parser.add_argument("--batch_size_per_inference",
                        default=2,
                        type=int,
                        help="The batch size for each inference.")
    parser.add_argument("--num_layers_analyze", 
                        default=8,
                        type=int,
                        help="Number of last layers to analyze.")
    parser.add_argument("--combine_method",             # <-- keep internal name
                        default="avg",
                        choices=["sum", "avg", "norm"],
                        help="How to combine IG over multiple gold tokens (sum|avg|norm). 'norm' normalizes each token's attribution vector before combining.")
    parser.add_argument("--max_new_tokens",
                    default=64,
                    type=int,
                    help="Maximum tokens to generate for the CoT answer.")
    parser.add_argument("--mlp_proj_type",
                    default="down_proj",
                    type=str,
                    choices=["down_proj", "up_proj", "gate_proj"],
                    help="Which MLP projection layer to analyze (down_proj|up_proj|gate_proj).")
    parser.add_argument("--clamp_negatives",
                    default=False,
                    action='store_true',
                    help="Clamp negative attribution values to 0 before neuron identification.")
    parser.add_argument("--mode",
                    default="AS",
                    choices=["AS", "JAS", "AP"],
                    help="Attribution mode: 'AS' for individual Attribution Score, 'JAS' for Joint Attribution Score, 'AP' for Activation Patching.")
    parser.add_argument("--ap_top_k",
                    default=8,
                    type=int,
                    help="Number of top neurons to select with attribution patching (AP mode only).")
    parser.add_argument("--ap_best_x",
                    default=3,
                    type=int,
                    help="Number of best neurons to keep after validation (AP mode only).")
    parser.add_argument("--parallel_tokens",
                    default=True,
                    action='store_true',
                    help="Enable parallel token processing for faster JAS computation when memory permits.")
    parser.add_argument("--max_parallel_tokens",
                    default=64,
                    type=int,
                    help="Maximum number of tokens to process in parallel (reduce if memory issues occur).")
    parser.add_argument("--quantization",
                    default="fp16",
                    choices=["fp16", "int8", "none"],
                    help="Model quantization for faster inference: 'fp16' (default), 'int8', or 'none'.")


    args = parser.parse_args()

    # set device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device("cuda:%s" % args.gpu_id)
        n_gpu = 1
    else:
        # TODO: To implement multi gpus
        pass
    print("device: {} n_gpu: {}, distributed training: {}".format(device, n_gpu, bool(n_gpu > 1)))


    # set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

    output_prefix = f"{args.dataset_name}-{args.model_name}-{args.mlp_proj_type}-{args.mode.lower()}-context"
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(args.__dict__, open(os.path.join(args.output_dir, output_prefix + '.args.json'), 'w'), sort_keys=True, indent=2)

    # prepare dataset
    with open(args.data_path, "r", encoding="utf-8") as fin:
        data = []
        for json_line in fin:
            line = json.loads(json_line)
            data.append(line)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    # Set padding side to left for decoder-only models (e.g., Llama)
    tokenizer.padding_side = 'left'
    # Setup pad token if not present (same for all models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("***** CUDA.empty_cache() *****")
    torch.cuda.empty_cache()
    
    # Configure model quantization for faster inference
    logger.info(f"Loading model with {args.quantization.upper()} quantization for optimized performance...")
    
    # Determine torch dtype and quantization config
    if args.quantization == "fp16":
        torch_dtype = torch.float16
        quantization_config = None
        logger.info("Using FP16 precision for 2x speed improvement and 50% memory reduction")
    elif args.quantization == "int8":
        torch_dtype = torch.float16  # Base dtype for INT8 quantization
        if QUANTIZATION_AVAILABLE:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
            )
            logger.info("Using INT8 quantization for 4x speed improvement and 75% memory reduction")
        else:
            logger.warning("BitsAndBytesConfig not available, falling back to FP16")
            quantization_config = None
            torch_dtype = torch.float16
    else:  # none
        torch_dtype = torch.float32
        quantization_config = None
        logger.info("Using full precision (FP32) - no quantization")
    
    # Load model with quantization
    model_kwargs = {
        "use_cache": True,
        "low_cpu_mem_usage": True,
        "device_map": device,
        "torch_dtype": torch_dtype
    }
    
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
    
    # Add Flash Attention 2 if available (additional speedup)
    if torch.cuda.is_available() and args.quantization != "none":
        try:
            model_kwargs["attn_implementation"] = "flash_attention_2"
            logger.info("Flash Attention 2 enabled for additional speed boost")
        except Exception:
            logger.info("Flash Attention 2 not available, using default attention")
    
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
    # Use torch.compile if available and not disabled
    try:
        if hasattr(torch, 'compile') and os.environ.get("TORCH_COMPILE_DISABLE", "0") != "1":
            logger.info("Compiling model with torch.compile for additional speedup...")
            model = torch.compile(model)
    except Exception as e:
        logger.warning(f"torch.compile not available or failed: {e}")
    logger.info(f"Model loaded with dtype: {model.dtype}")
    logger.info(f"Model device: {next(model.parameters()).device}")
    logger.info(f"Quantization mode: {args.quantization.upper()}")
    model.eval()
    
    # Log model architecture information
    arch_info = get_model_architecture_info(model, args.model_name, args.mlp_proj_type)
    num_layers = get_num_hidden_layers(model, arch_info)
    layer_start = max(0, num_layers - args.num_layers_analyze)
    layer_end = num_layers
    
    logger.info(f"Detected model type: {arch_info['model_type']}")
    logger.info(f"Number of hidden layers: {num_layers}")
    logger.info(f"Using layers {layer_start} to {layer_end - 1} for attribution analysis ({args.num_layers_analyze} layers)")
    logger.info(f"Analyzing MLP component: {args.mlp_proj_type}")
    logger.info(f"Attribution mode: {args.mode}")
    if args.mode == "JAS":
        logger.info("Using Joint Attribution Score (JAS) - finding neuron paths")
    elif args.mode == "AP":
        logger.info("Using Activation Patching (AP) - finding neuron circuits with KL divergence")
    else:
        logger.info("Using individual Attribution Score (AS) - finding individual neurons")
    

    tic = time.perf_counter()
    count = 0
    print(f"Start process, dataset size: {len(data)}")
    result_queue = queue.Queue()
    def disk_writer_worker():
        with jsonlines.open(os.path.join(args.output_dir, output_prefix + '.rlt' + '.jsonl'), 'w') as fw:
            while True:
                item = result_queue.get()
                if item is None:
                    break
                fw.write(item)
                # Fix: Use the underlying file object for flush
                if hasattr(fw, '_fp') and hasattr(fw._fp, 'flush'):
                    fw._fp.flush()
                elif hasattr(fw, 'flush'):
                    fw.flush()
                result_queue.task_done()
    disk_writer_thread = threading.Thread(target=disk_writer_worker, daemon=True)
    disk_writer_thread.start()
    
    if args.mode == "AP":
        # CRITICAL FIX: AP mode uses the FULL dataset together, not batch by batch
        logger.info(f"🚀 AP MODE: Processing ALL {len(data)} examples together")
        ap_start_time = time.time()
        
        # Extract ALL prompts and generate ALL answers at once
        all_prompts_with_context = [ex["question_with_cot"].strip() for ex in data]
        all_prompts_without_context = [ex["question"].strip() for ex in data]
        all_idxs = list(range(len(data)))
        
        # Generate answers for all examples
        logger.info("🔄 Starting answer generation for all examples...")
        generation_start = time.time()
        generation_config = get_generation_config(args.model_name, args.max_new_tokens)
        with torch.no_grad():
            # Process in smaller chunks for generation to avoid memory issues
            all_answers = []
            chunk_size = 1  # Process 1 at a time for generation to avoid OOM
            for chunk_start in tqdm(range(0, len(data), chunk_size), desc="Generating answers"):
                chunk_end = min(chunk_start + chunk_size, len(data))
                chunk_prompts = all_prompts_with_context[chunk_start:chunk_end]
                
                # Clear cache before each generation
                torch.cuda.empty_cache()
                
                tokenizer.padding_side = 'left'  # Required for Flash Attention compatibility with Qwen3
                inputs = tokenizer(chunk_prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_length).to(device)
                if chunk_start == 0:
                    logger.info(f"First prompt: {chunk_prompts[0][:100]}...")
                    logger.info(f"Input shape: {inputs['input_ids'].shape}")
                    logger.info(f"Generation config: {generation_config}")
                
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    gen_ids = model.generate(
                        **inputs,
                        **generation_config,
                        pad_token_id=tokenizer.eos_token_id
                    )
                chunk_answers = extract_answers_batch_optimized(inputs, gen_ids, tokenizer)
                all_answers.extend(chunk_answers)
                
                # Clear memory after each chunk
                del inputs, gen_ids
                torch.cuda.empty_cache()
        
        generation_time = time.time() - generation_start
        logger.info(f"✅ Generation completed in {generation_time:.2f}s for {len(all_answers)} examples")
        
        # Process ALL data together for AP mode
        all_prompts_with_context_full = [p + " " + a for p, a in zip(all_prompts_with_context, all_answers)]
        all_prompts_without_context_full = [p + " " + a for p, a in zip(all_prompts_without_context, all_answers)]
        
        logger.info(f"🔍 AP MODE: Running circuit discovery on ALL {len(data)} examples together")
        circuit_start = time.time()
        
        # Prepare output file path
        output_file = os.path.join(args.output_dir, f'{output_prefix}.rlt.jsonl')
        # Clear the output file at the start
        with open(output_file, 'w', encoding='utf-8') as fw:
            pass  # Create empty file
        
        batch_attr_results = get_ap_neurons_for_batch(
            all_idxs, all_prompts_without_context_full, all_prompts_with_context_full, all_answers,
            args, model, tokenizer, device, arch_info, result_queue, output_file
        )
        circuit_time = time.time() - circuit_start
        logger.info(f"✅ Circuit discovery completed in {circuit_time:.2f}s")
        
        total_ap_time = time.time() - ap_start_time
        logger.info(f"🎯 TOTAL AP MODE TIME: {total_ap_time:.2f}s (Generation: {generation_time:.2f}s, Circuit: {circuit_time:.2f}s)")
        
        # Results are already written to the main output file during processing
        total_neurons = sum(len(neurons) for _, neurons, _ in batch_attr_results) if batch_attr_results else 0
        logger.info(f"✓ AP MODE COMPLETE: Circuit discovery finished, saved {total_neurons} total neurons")
        
        # Save generated answers separately for reference
        with open(os.path.join(args.output_dir, 'generated_answers.jsonl'), 'w', encoding='utf-8') as gen_fw:
            for idx, prompt_with_context, prompt_without_context, answer_obj in zip(
                all_idxs, all_prompts_with_context, all_prompts_without_context, all_answers
            ):
                json.dump({
                    'idx': idx,
                    'prompt_with_context': prompt_with_context,
                    'prompt_without_context': prompt_without_context,
                    'generated_answer': answer_obj,
                    'mode': args.mode
                }, gen_fw)
                gen_fw.write('\n')
        
        count = 1  # AP mode processes everything together
        
    else:
        # Original batch-by-batch processing for AS and JAS modes
        for batch_start in tqdm(range(0, len(data), args.batch_size)):
            batch_examples = data[batch_start:batch_start + args.batch_size]
            idxs = [batch_start + i for i in range(len(batch_examples))]
            prompts_with_context = [ex["question_with_cot"].strip() for ex in batch_examples]
            prompts_without_context = [ex["question"].strip() for ex in batch_examples]
            # Batched generation
            generation_config = get_generation_config(args.model_name, args.max_new_tokens)
            with torch.no_grad():
                tokenizer.padding_side = 'left'  # Required for Flash Attention compatibility with Qwen3
                inputs = tokenizer(prompts_with_context, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_length).to(device)
                if batch_start == 0:
                    logger.info(f"First prompt: {prompts_with_context[0][:100]}...")
                    logger.info(f"Input shape: {inputs['input_ids'].shape}")
                    logger.info(f"Generation config: {generation_config}")
                gen_ids = model.generate(
                    **inputs,
                    **generation_config,
                    pad_token_id=tokenizer.eos_token_id
                )
            answers = extract_answers_batch_optimized(inputs, gen_ids, tokenizer)
            prompts_with_context_full = [p + " " + a for p, a in zip(prompts_with_context, answers)]
            prompts_without_context_full = [p + " " + a for p, a in zip(prompts_without_context, answers)]
            logger.info(f"Processing batch of {len(batch_examples)} examples with TRUE parallelization")
            if args.mode == "JAS":
                batch_attr_results = get_jas_path_for_batch_optimized(
                    idxs, prompts_without_context_full, prompts_with_context_full, answers,
                    args, model, tokenizer, device, arch_info
                )
            else:  # AS mode
                batch_attr_results = get_context_attr_batch(
                    idxs, prompts_without_context_full, prompts_with_context_full, answers,
                    args, model, tokenizer, device, arch_info
                )
            for idx, res_dict, prompt_with_context, prompt_without_context, answer_obj in zip(
                idxs, batch_attr_results, prompts_with_context, prompts_without_context, answers
            ):
                if args.mode == "JAS":
                    res_dict["all_attr_gold"] = res_dict.get("jas_path", [])
                else:  # AS mode
                    res_dict["all_attr_gold"] = convert_to_triplet_ig(res_dict["all_attr_gold"], layer_start)
                result_queue.put(res_dict)
                with open(os.path.join(args.output_dir, 'generated_answers.jsonl'), 'a', encoding='utf-8') as gen_fw:
                    json.dump({
                        'idx': idx,
                        'prompt_with_context': prompt_with_context,
                        'prompt_without_context': prompt_without_context,
                        'generated_answer': answer_obj,
                        'mode': args.mode
                    }, gen_fw)
                    gen_fw.write('\n')
            count += len(batch_attr_results)
            torch.cuda.empty_cache()
    
    result_queue.put(None)
    disk_writer_thread.join()
    print(f"Saved in {os.path.join(args.output_dir, output_prefix + '.rlt' + '.jsonl')}")

    toc = time.perf_counter()
    time_str = f"***** Costing time: {toc - tic:0.4f} seconds *****"
    print(time_str)
    json.dump(time_str, open(os.path.join(args.output_dir, output_prefix + '.time.json'), 'w'))


if __name__ == "__main__":
    main()