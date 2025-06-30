import logging
import argparse
import os
import sys
import subprocess
import tempfile
import json

# Core libraries for computation
import torch
import random
import numpy as np

# Transformers libraries
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

# Add the src directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.enhance_model import enhance_neurons

# for llm harness evaluation (minimal imports)
from lm_eval.evaluator import simple_evaluate

# VLLM imports for faster inference
try:
    import vllm
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("VLLM not available. Install with: pip install vllm")



# set logger
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)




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
        "model_type": "unknown",
        "mlp_proj_type": mlp_proj_type
    }
    
    # Override specific values for known models
    if "qwen" in model_name_lower:
        arch_info["model_type"] = "qwen"
    elif "llama" in model_name_lower:
        arch_info["model_type"] = "llama"
    elif "gemma" in model_name_lower:
        arch_info["model_type"] = "gemma"
        arch_info["tokenizer_needs_space"] = True  # Only Gemma needs space
    else:
        logger.warning(f"Unknown model type {model_name}, using default architecture")
    
    return arch_info


def get_generation_config(model_name, max_new_tokens):
    """
    Get model-specific generation configuration for lm-evaluation-harness.
    """
    model_name_lower = model_name.lower()
    
    base_config = {
        "max_new_tokens": max_new_tokens,
        "temperature": 0.0,  # Deterministic for evaluation
        "top_p": 1.0,
        "do_sample": False
    }
    
    if "qwen" in model_name_lower:
        # Qwen-specific generation settings
        return {
            **base_config,
            "repetition_penalty": 1.05,  # Qwen often benefits from repetition penalty
        }
    else:
        # Default settings
        return base_config


def setup_tokenizer_for_model(tokenizer, model_name):
    """
    Setup tokenizer with model-specific configurations.
    """
    model_name_lower = model_name.lower()
    
    # Setup pad token if not present (same for all models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer


def get_vllm_model_args(model_path, arch_info, args):
    """
    Get model arguments optimized for VLLM backend.
    """
    base_args = {
        "trust_remote_code": "True",
        "dtype": "half",  # Use fp16 for faster inference
        "max_model_len": str(args.max_new_tokens + 1024),  # Set reasonable context length
        "gpu_memory_utilization": str(args.vllm_gpu_memory_utilization),
        "tensor_parallel_size": str(args.vllm_tensor_parallel_size),
    }
    
    model_type = arch_info.get("model_type", "unknown")
    
    if model_type == "qwen":
        # Qwen-specific optimizations for VLLM
        base_args.update({
            "enforce_eager": "False",  # Use CUDA graphs for better performance
        })
    elif model_type == "llama":
        # Llama-specific optimizations for VLLM
        base_args.update({
            "enforce_eager": "False",
        })
    elif model_type == "gemma":
        # Gemma-specific optimizations for VLLM
        base_args.update({
            "enforce_eager": "False",
        })
    
    # Create the model_args string for lm_eval command
    args_list = [f"pretrained={model_path}"]
    args_list.extend([f"{k}={v}" for k, v in base_args.items()])
    
    return ",".join(args_list)


def get_harness_model_args(model_path, arch_info, args):
    """
    Get model arguments optimized for lm-evaluation-harness based on model architecture.
    """
    base_args = {
        "trust_remote_code": "True",
        "load_in_8bit": "True" if torch.cuda.is_available() else "False",
        "low_cpu_mem_usage": "True",
        "use_fast_tokenizer": "True"
    }
    
    model_type = arch_info.get("model_type", "unknown")
    
    if model_type == "qwen":
        # Qwen-specific optimizations (removed torch_dtype to avoid conflicts)
        base_args.update({
            "attn_implementation": "flash_attention_2" if hasattr(args, 'use_flash_attention') else "eager"
        })
    elif model_type == "llama":
        # Llama-specific optimizations (removed torch_dtype to avoid conflicts)
        pass
    elif model_type == "gemma":
        # Gemma-specific optimizations (removed torch_dtype to avoid conflicts)
        pass
    
    # Create the model_args string for lm_eval command
    args_list = [f"pretrained={model_path}"]
    args_list.extend([f"{k}={v}" for k, v in base_args.items()])
    
    return ",".join(args_list)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    # Basic parameters
    parser.add_argument("--model_path",
                        default=None,
                        type=str,
                        required=True,
                        help="Path to pretrained model or model identifier from huggingface.co/models.")
    parser.add_argument("--output_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--metric_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The output directory where the implementation metrics will be written.")
    parser.add_argument("--model_name",
                        default=None,
                        type=str,
                        help="Model name as output prefix to indentify each running of experiment.")
    parser.add_argument("--cn_dir",
                        default=None,
                        type=str,
                        required=True,
                        help="The directory where important positions are stored.")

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
                        help="available gpu_id id")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help="random seed for initialization")
    parser.add_argument("--enhance_cn_num",
                        default=20,
                        type=float,
                        help="The number of context-aware neurons to be erased (or percentage if --percentage flag is set)")
    parser.add_argument("--percentage",
                        default=False,
                        action='store_true',
                        help="Set this flag to treat enhance_cn_num as percentage of total available neurons instead of absolute number")
    parser.add_argument("--enhance_strength",
                        type=float,
                        required=True,
                        help="The factor by which the weights of the context neurons need to be enhanced.")    
    parser.add_argument("--do_random_cn",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to randomly select context-aware neurons to operate on")
    parser.add_argument("--use_instruction_prompt",
                        default=False,
                        action='store_true',
                        help="Set this flag if you want to use instruction prompt.")
    parser.add_argument("--instruction_prompt_type",
                        type=str)
    parser.add_argument("--max_new_tokens",
                        default=200,
                        type=int,
                        help="The maximum number of new tokens to generate (must be less than max context window)")
    parser.add_argument("--no_of_samples",
                        default=20,
                        type=int,
                        help="The number of samples to generate for evaluation")
    parser.add_argument("--batch_size",
                        default=20,
                        type=int,
                        help="Batch size for evaluation")
    parser.add_argument("--mlp_proj_type",
                        default="down_proj",
                        type=str,
                        choices=["down_proj", "up_proj", "gate_proj"],
                        help="Which MLP projection layer to analyze (down_proj|up_proj|gate_proj).")
    parser.add_argument("--use_vllm",
                        default=False,
                        action='store_true',
                        help="Use VLLM backend for faster inference during evaluation")
    parser.add_argument("--vllm_gpu_memory_utilization",
                        default=0.85,
                        type=float,
                        help="GPU memory utilization for VLLM (0.0-1.0)")
    parser.add_argument("--vllm_tensor_parallel_size",
                        default=1,
                        type=int,
                        help="Number of GPUs to use for tensor parallelism in VLLM")

    args = parser.parse_args()

    # set device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        n_gpu = 0
    elif len(args.gpu_id) == 1:
        device = torch.device("cuda:%s" % args.gpu_id)
        n_gpu = 1
    else:
        # !!! to implement multi-gpus
        pass
    logger.info("device: {} n_gpu: {}, distributed training: {}".format(device, n_gpu, bool(n_gpu > 1)))

    # set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)
        
    # No need to limit max_new_tokens since we'll set the correct max_length below

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.metric_dir, exist_ok=True)


    # ========================== load model and tokenizer ===============================
    # Clear CUDA before loading model
    logger.info("***** Clearing CUDA cache before model loading *****")
    torch.cuda.empty_cache()
    
    # Optimize config loading
    logger.info(f"Loading model from {args.model_path}")
    
    # Load tokenizer first (smaller memory footprint)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,  # Use fast tokenizer for better performance
    )
    
    # Setup tokenizer with model-specific configurations
    tokenizer = setup_tokenizer_for_model(tokenizer, args.model_name)
    
    # Optimize model loading with torch.cuda.amp for mixed precision
    with torch.cuda.amp.autocast():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            use_cache=True,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,  # Use fp16 for faster computation
            device_map=device,
        )
    
    # Get model architecture information
    arch_info = get_model_architecture_info(model, args.model_name, args.mlp_proj_type)
    logger.info(f"Detected model type: {arch_info['model_type']}")
    logger.info(f"Architecture info: {arch_info}")
    logger.info(f"Tokenizer needs space prefix: {arch_info['tokenizer_needs_space']}")
    logger.info(f"Analyzing MLP component: {args.mlp_proj_type}")
    
    # Set model to evaluation mode immediately to free memory
    model.eval()
    
    logger.info("***** Model loaded successfully, clearing cache *****")
    torch.cuda.empty_cache()

    
    # calculate and enhance context neurons with performance optimizations
    if args.enhance_strength != 1.0:
        logger.info(f'Evaluating enhanced model with strength {args.enhance_strength}...')
        # Use torch.cuda.amp for mixed precision during enhancement
        with torch.cuda.amp.autocast():
            model, cns = enhance_neurons(args=args, model=model)
        
        # Clear CUDA memory after enhancement
        logger.info("***** CUDA.empty_cache() after enhancement *****")
        torch.cuda.empty_cache()
    else:
        logger.info(f'Evaluating original model...')
        cns = []


    logger.info("***** Running evaluation on GSM8K using lm-evaluation-harness *****")
    
    # Check if VLLM should be used and is available
    use_vllm = args.use_vllm and VLLM_AVAILABLE
    if args.use_vllm and not VLLM_AVAILABLE:
        logger.warning("VLLM requested but not available. Falling back to HuggingFace backend.")
        logger.warning("Install VLLM with: pip install vllm")
    
    if use_vllm:
        logger.info("Using VLLM backend for faster inference")
        model_backend = "vllm"
    else:
        logger.info("Using HuggingFace backend")
        model_backend = "hf"
    
    # Set environment variables properly to avoid warnings
    # HF_HOME is the recommended replacement for TRANSFORMERS_CACHE
    os.environ["HF_HOME"] = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    # Don't remove TRANSFORMERS_CACHE if it exists as it might be used by other code
    # Just log a note about it
    if "TRANSFORMERS_CACHE" in os.environ:
        logger.info("Note: TRANSFORMERS_CACHE is deprecated and will be removed in v5 of Transformers. Using HF_HOME instead.")
    
    # Pass model args correctly as a dictionary for the HFLM constructor
    # Note on max_length: The lm_eval library hardcodes max_gen_toks=256 in the HFLM class.
    # In generate_until method, it calculates max_ctx_len = max_length - max_gen_toks
    # and requires max_ctx_len > 0, so max_length must be > 256.
    # That's why we set max_length to args.max_new_tokens + 256 here.
    model_args = {
        "pretrained": model,  # Pass the model instance
        "tokenizer": tokenizer,  # Pass the tokenizer
        "max_length": args.max_new_tokens + 256,  # Maximum tokens to generate + context length (hardcoded max_gen_toks in library is 256)
        "device": str(device),  # Device to use
    }
    samples_out_path = os.path.join(args.output_dir, f"gsm8k-{args.model_name}-{args.enhance_cn_num}-{args.enhance_strength}")

    # Use a context manager for temporary directory with cleanup
    with tempfile.TemporaryDirectory() as temp_model_dir:
        logger.info(f"Saving model to temporary directory: {temp_model_dir}")
        
        # Use torch.jit.save for faster saving if possible
        try:
            # Faster saving with minimal files
            model.save_pretrained(
                temp_model_dir,
                safe_serialization=True,  # Use safetensors for faster saving
                max_shard_size="2GB"      # Optimize shard size for faster saving
            )
            tokenizer.save_pretrained(temp_model_dir)
            logger.info("Model saved successfully using optimized method")
        except Exception as e:
            logger.warning(f"Optimized saving failed: {e}, falling back to standard save")
            model.save_pretrained(temp_model_dir)
            tokenizer.save_pretrained(temp_model_dir)
        
        # Different memory management strategies for VLLM vs HF
        if use_vllm:
            # For VLLM, we can completely free the model since VLLM will load it fresh
            logger.info("Freeing up all GPU memory for VLLM - VLLM will load the model independently")
            del model
            del tokenizer
            torch.cuda.empty_cache()
            
            # Get VLLM-specific model arguments
            model_args_str = get_vllm_model_args(temp_model_dir, arch_info, args)
        else:
            # For HF backend, keep a CPU copy as before
            logger.info("Freeing up GPU memory by moving model to CPU and clearing cache")
            model_cpu = model.to('cpu')  # Keep a CPU copy
            del model  # Delete the original model
            torch.cuda.empty_cache()  # Clear CUDA cache
            
            # Get HF-specific model arguments
            model_args_str = get_harness_model_args(temp_model_dir, arch_info, args)
        
        # Set various optimization environment variables
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
        env["TOKENIZERS_PARALLELISM"] = "true"  # Enable parallel tokenization
        env["TF_CPP_MIN_LOG_LEVEL"] = "2"      # Reduce TensorFlow logging noise
        
        # 3. Construct the command-line arguments for the harness with architecture-aware settings
        command = [
            "lm_eval",
            "--model", model_backend,
            "--model_args", model_args_str,
            "--tasks", "gsm8k",
            "--num_fewshot", "1",
            "--limit", str(args.no_of_samples),
            "--output_path", samples_out_path,
            "--log_samples",
            "--device", str(device),
            "--batch_size", str(args.batch_size),
        ]
        
        # Add VLLM-specific optimizations
        if use_vllm:
            # VLLM can handle larger batch sizes more efficiently
            vllm_batch_size = min(args.batch_size * 2, 64)  # Scale up batch size for VLLM
            command[-1] = str(vllm_batch_size)  # Update batch size
            logger.info(f"Using VLLM with optimized batch size: {vllm_batch_size}")

        # 4. Execute the harness as a subprocess with optimized settings
        logger.info(f"Running command: {' '.join(command)}")
        
        # Use subprocess with optimized settings
        try:
            subprocess_result = subprocess.run(
                command, 
                capture_output=True, 
                text=True, 
                env=env,
                timeout=3000  # 45 minute timeout as safeguard
            )
            
            if subprocess_result.returncode != 0:
                logger.error("lm-evaluation-harness command failed!")
                logger.error(f"STDOUT: {subprocess_result.stdout}")
                logger.error(f"STDERR: {subprocess_result.stderr}")
                sys.exit(1) # Exit if the command failed
            
            logger.info("lm-evaluation-harness command completed successfully.")
        except subprocess.TimeoutExpired:
            logger.error("lm-evaluation-harness command timed out after 45 minutes")
            sys.exit(1)
            
        # Restore model to GPU only if using HF backend
        if not use_vllm:
            model = model_cpu.to(device)
            del model_cpu  # Clean up CPU copy

        # Clear CUDA memory after subprocess execution
        logger.info("***** CUDA.empty_cache() *****")
        torch.cuda.empty_cache()
        
        # Move model back to the original device only if using HF backend
        if not use_vllm:
            model = model.to(device)

    # Extract important results from stdout instead of printing everything
    logger.info("--- lm_eval Results Summary ---")
    
    # Only extract the relevant results section from stdout
    results_lines = []
    in_results_section = False
    for line in subprocess_result.stdout.split('\n'):
        if "Results for gsm8k" in line:
            in_results_section = True
        if in_results_section:
            results_lines.append(line)
            print(line)
        if in_results_section and line.strip() == "":
            in_results_section = False
    
    logger.info("--- End of Results Summary ---")
    
    # Aggressive memory cleanup before exiting
    logger.info("***** Final memory cleanup *****")
    if not use_vllm and 'model' in locals():
        del model
    if 'tokenizer' in locals():
        del tokenizer
    torch.cuda.empty_cache()
    
    # Force garbage collection
    import gc
    gc.collect()
        

if __name__ == "__main__":
    main()