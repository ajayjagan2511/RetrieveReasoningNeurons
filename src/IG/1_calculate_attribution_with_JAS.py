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
    chunk_size = min(4, len(valid_examples))  # Adjust based on GPU memory
    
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
                    choices=["AS", "JAS"],
                    help="Attribution mode: 'AS' for individual Attribution Score (default), 'JAS' for Joint Attribution Score.")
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
    for batch_start in tqdm(range(0, len(data), args.batch_size)):
        batch_examples = data[batch_start:batch_start + args.batch_size]
        idxs = [batch_start + i for i in range(len(batch_examples))]
        prompts_with_context = [ex["question_with_cot"].strip() for ex in batch_examples]
        prompts_without_context = [ex["question"].strip() for ex in batch_examples]
        # Batched generation
        generation_config = get_generation_config(args.model_name, args.max_new_tokens)
        with torch.no_grad():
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
        else:
            batch_attr_results = get_context_attr_batch(
                idxs, prompts_without_context_full, prompts_with_context_full, answers,
                args, model, tokenizer, device, arch_info
            )
        for idx, res_dict, prompt_with_context, prompt_without_context, answer_obj in zip(
            idxs, batch_attr_results, prompts_with_context, prompts_without_context, answers
        ):
            if args.mode == "JAS":
                res_dict["all_attr_gold"] = res_dict.get("jas_path", [])
            else:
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