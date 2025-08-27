import logging
import argparse
import os
import sys
import subprocess
import tempfile
import glob
import yaml
import json

# Core libraries for computation
import torch
import random
import numpy as np

# Transformers libraries
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

# Add the src directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'IG')))
from IG.utils.enhance_model import enhance_neurons

# for llm harness evaluation (minimal imports)
from lm_eval.evaluator import simple_evaluate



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
                        default=0,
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
                        help="Set this flag to use vLLM for inference (faster, but requires vllm package)")
    parser.add_argument("--task",
                        default="gsm8k",
                        type=str,
                        help="Task name for evaluation (e.g., gsm8k, gsm_plus)")
    parser.add_argument("--mode",
                        default="AS",
                        type=str,
                        choices=["AS", "JAS", "AP"],
                        help="Mode for evaluation: AS (Single attribution) or JAS (Joint attribution) or AP (Attribution Patching)")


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
        

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.metric_dir, exist_ok=True)


    # ========================== load model and tokenizer ===============================
    # Clear CUDA before loading model
    logger.info("***** Clearing CUDA cache before model loading *****")
    torch.cuda.empty_cache()
    
    # Optimize config loading
    logger.info(f"Loading model from {args.model_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,  # Use fast tokenizer for better performance
    )
    
    # Setup tokenizer with model-specific configurations
    tokenizer = setup_tokenizer_for_model(tokenizer, args.model_name)
    
    # Mixed precision
    with torch.cuda.amp.autocast():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            use_cache=True,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,  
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
        # Mixed precision
        with torch.cuda.amp.autocast():
            model, cns = enhance_neurons(args=args, model=model)
        
        # Clear CUDA memory after enhancement
        logger.info("***** CUDA.empty_cache() after enhancement *****")
        torch.cuda.empty_cache()
    else:
        logger.info(f'Evaluating original model...')
        cns = []

    logger.info("***** Running evaluation on GSM8K using lm-evaluation-harness *****")
    
    # HF_HOME is the recommended replacement for TRANSFORMERS_CACHE to avoid warnings
    os.environ["HF_HOME"] = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    if "TRANSFORMERS_CACHE" in os.environ:
        logger.info("Note: TRANSFORMERS_CACHE is deprecated and will be removed in v5 of Transformers. Using HF_HOME instead.")
    
    # Context manager for temporary directory with cleanup
    with tempfile.TemporaryDirectory() as temp_model_dir:
        logger.info(f"Saving model to temporary directory: {temp_model_dir}")
        try:
            model.save_pretrained(
                temp_model_dir,
                safe_serialization=True,
                max_shard_size="2GB"
            )
            tokenizer.save_pretrained(temp_model_dir)
            logger.info("Model saved successfully using optimized method")
        except Exception as e:
            logger.warning(f"Optimized saving failed: {e}, falling back to standard save")
            model.save_pretrained(temp_model_dir)
            tokenizer.save_pretrained(temp_model_dir)
        
        # Free up GPU memory before running subprocess - use del for more aggressive cleanup
        logger.info("Freeing up GPU memory by moving model to CPU and clearing cache")
        model_cpu = model.to('cpu')
        del model
        torch.cuda.empty_cache()
        
        # Set various optimization environment variables
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
        env["TOKENIZERS_PARALLELISM"] = "true"
        env["TF_CPP_MIN_LOG_LEVEL"] = "2"
        
        # Patch the task YAML for vLLM to set max_tokens before evaluation
        # Dynamically set YAML path based on task
        if args.task == "minerva_math_algebra":
            task_yaml = "/home/ajayjagan2511/miniconda3/envs/IRCAN/lib/python3.12/site-packages/lm_eval/tasks/minerva_math/minerva_math_algebra.yaml"
            if args.use_vllm:
                # Read YAML as text
                with open(task_yaml, 'r') as f:
                    lines = f.readlines()
                new_lines = []
                in_gen_kwargs = False
                gen_kwargs_indent = None
                max_tokens_set = False
                for line in lines:
                    if line.strip().startswith('generation_kwargs:'):
                        in_gen_kwargs = True
                        gen_kwargs_indent = len(line) - len(line.lstrip())
                        new_lines.append(line)
                        continue
                    if in_gen_kwargs:
                        # Check for next top-level key
                        if len(line.strip()) > 0 and (len(line) - len(line.lstrip())) <= gen_kwargs_indent and not line.strip().startswith('-'):
                            # End of generation_kwargs block
                            if not max_tokens_set:
                                new_lines.append(' ' * (gen_kwargs_indent + 2) + f"max_tokens: {args.max_new_tokens}\n")
                                max_tokens_set = True
                            in_gen_kwargs = False
                    if in_gen_kwargs and line.strip().startswith('max_tokens:'):
                        # Replace existing max_tokens
                        new_lines.append(' ' * (gen_kwargs_indent + 2) + f"max_tokens: {args.max_new_tokens}\n")
                        max_tokens_set = True
                        continue
                    new_lines.append(line)
                # If generation_kwargs is at the end and max_tokens not set
                if in_gen_kwargs and not max_tokens_set:
                    new_lines.append(' ' * (gen_kwargs_indent + 2) + f"max_tokens: {args.max_new_tokens}\n")
                with open(task_yaml, 'w') as f:
                    f.writelines(new_lines)
                logger.info(f"Set generation_kwargs.max_tokens: {args.max_new_tokens} in {task_yaml} (text-patched for custom YAML)")
        elif args.task == "mmlu" and args.use_vllm:
            mmlu_dir = "/home/ajayjagan2511/miniconda3/envs/IRCAN/lib/python3.12/site-packages/lm_eval/tasks/mmlu/"
            yaml_files = glob.glob(os.path.join(mmlu_dir, "*.yaml"))
            for task_yaml in yaml_files:
                with open(task_yaml, 'r') as f:
                    data = yaml.safe_load(f)
                if 'max_tokens' in data:
                    del data['max_tokens']
                if 'generation_kwargs' not in data or data['generation_kwargs'] is None:
                    data['generation_kwargs'] = {}
                data['generation_kwargs']['max_tokens'] = args.max_new_tokens
                with open(task_yaml, 'w') as f:
                    yaml.dump(data, f, default_flow_style=False, sort_keys=False)
            logger.info(f"Set generation_kwargs.max_tokens: {args.max_new_tokens} in all MMLU YAMLs")
        elif args.task == "hellaswag" and args.use_vllm:
            yaml_files = "/home/ajayjagan2511/miniconda3/envs/IRCAN/lib/python3.1/site-packages/lm_eval/tasks/hellaswag/hellaswag.yaml"
            # Check for custom tags before loading YAML
            with open(yaml_files, 'r') as f:
                yaml_text = f.read()
            if "!function" in yaml_text or "!" in yaml_text:
                logger.info(f"Task {args.task} uses custom tags, skipping YAML modification")
            else:
                with open(yaml_files, 'r') as f:
                    data = yaml.safe_load(f)
                if 'max_tokens' in data:
                    del data['max_tokens']
                if 'generation_kwargs' not in data or data['generation_kwargs'] is None:
                    data['generation_kwargs'] = {}
                data['generation_kwargs']['max_tokens'] = args.max_new_tokens
                with open(yaml_files, 'w') as f:
                    yaml.dump(data, f, default_flow_style=False, sort_keys=False)
                logger.info(f"Set generation_kwargs.max_tokens: {args.max_new_tokens} in hellaswag YAML")
        else:
            task_yaml = f"/home/ajayjagan2511/miniconda3/envs/IRCAN/lib/python3.12/site-packages/lm_eval/tasks/{args.task}/{args.task}.yaml"
            if args.use_vllm:
                try:
                    with open(task_yaml, 'r') as f:
                        data = yaml.load(f, Loader=yaml.FullLoader)
                except yaml.constructor.ConstructorError:
                    # Task uses custom classes with !function tags, skip YAML modification
                    logger.info(f"Task {args.task} uses custom classes, skipping YAML modification")
                    data = None
                
                if data is not None:
                    if 'max_tokens' in data:
                        del data['max_tokens']
                    if 'generation_kwargs' not in data or data['generation_kwargs'] is None:
                        data['generation_kwargs'] = {}
                    data['generation_kwargs']['max_tokens'] = args.max_new_tokens
                    with open(task_yaml, 'w') as f:
                        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
                    logger.info(f"Set generation_kwargs.max_tokens: {args.max_new_tokens} in {task_yaml} (removed root max_tokens if present)")
                else:
                    logger.info(f"Skipped modifying {task_yaml} due to custom class usage")
        
        # Construct the command-line arguments for the harness
        output_prefix = f"{args.task}-{args.model_name}-{args.enhance_cn_num}-{args.enhance_strength}"
        command = [
            "lm_eval",
            "--model", "vllm" if args.use_vllm else "hf",
            "--model_args", f"pretrained={temp_model_dir},dtype=float16,tensor_parallel_size=1" if args.use_vllm else get_harness_model_args(temp_model_dir, arch_info, args),
            "--tasks", args.task,
            "--num_fewshot", "1",
        ]
        if args.no_of_samples != 0:
            command.extend(["--limit", str(args.no_of_samples)])
        command.extend([
            "--output_path", os.path.join(args.output_dir, output_prefix),
            "--log_samples",
            "--device", str(device),
            "--batch_size", str(args.batch_size),
        ])
        if args.use_vllm:
            logger.warning("vLLM backend detected: --gen_kwargs will NOT be passed to lm-evaluation-harness due to backend limitations. Generation length will be determined by the task YAML only.")
        else:
            command.extend(["--gen_kwargs", f"max_new_tokens={args.max_new_tokens}"])
        
        logger.info(f"Running command: {' '.join(command)}")
        try:
            subprocess_result = subprocess.run(
                command, 
                capture_output=True, 
                text=True, 
                env=env,
                timeout=3000
            )
            if subprocess_result.returncode != 0:
                logger.error("lm-evaluation-harness command failed!")
                logger.error(f"STDOUT: {subprocess_result.stdout}")
                logger.error(f"STDERR: {subprocess_result.stderr}")
                sys.exit(1)
            logger.info("lm-evaluation-harness command completed successfully.")
        except subprocess.TimeoutExpired:
            logger.error("lm-evaluation-harness command timed out after 45 minutes")
            sys.exit(1)
        
        model = model_cpu.to(device)
        del model_cpu
        torch.cuda.empty_cache()
        model = model.to(device)

        # Save the temp_model_dir name for later use outside the with block
        temp_model_dir_basename = os.path.basename(temp_model_dir)

    # Extract important results from stdout instead of printing everything
    logger.info("--- lm_eval Results Summary ---")
    
    # Only extract the relevant results section from stdout
    results_lines = []
    in_results_section = False
    for line in subprocess_result.stdout.split('\n'):
        if f"Results for {args.task}" in line:
            in_results_section = True
        if in_results_section:
            results_lines.append(line)
            print(line)
        if in_results_section and line.strip() == "":
            in_results_section = False
    
    logger.info("--- End of Results Summary ---")

    # Custom accuracy evaluation (task-specific)
    if args.task.lower() not in ("mmlu","hellaswag"):
        logger.info(f"--- Running custom {args.task} accuracy evaluation ---")
        harness_output_dir = os.path.join(
            args.output_dir,
            output_prefix,
            f"__tmp__{os.path.basename(temp_model_dir)}"
        )
        samples_path = None
        for fname in os.listdir(harness_output_dir):
            if fname.startswith("samples") and fname.endswith(".jsonl"):
                samples_path = os.path.join(harness_output_dir, fname)
                break
        if not samples_path:
            logger.error(f"No samples*.jsonl file found in {harness_output_dir}")
            custom_acc_path = None
        else:
            custom_acc_path = os.path.join(harness_output_dir, "custom_accuracy.txt")
        try:
            if samples_path:
                if args.task == "gsm8k":
                    from IG.utils.eval_gsm8k_custom import evaluate_samples
                elif args.task == "gsm_plus":
                    from IG.utils.eval_gsm8k_custom import evaluate_samples
                else:
                    raise NotImplementedError(f"No custom accuracy evaluator for task {args.task}")
                acc = evaluate_samples(samples_path, custom_acc_path)
                logger.info(f"Custom {args.task} accuracy: {acc:.4f} (written to {custom_acc_path})")
            else:
                logger.error(f"Custom {args.task} accuracy evaluation skipped due to missing samples*.jsonl file.")
        except Exception as e:
            logger.error(f"Custom {args.task} accuracy evaluation failed: {e}")
    else:
        logger.info("Skipping custom accuracy evaluation for MMLU/Hellaswag; using harness results only.")

    # Aggressive memory cleanup before exiting
    logger.info("***** Final memory cleanup *****")
    del model
    del tokenizer
    torch.cuda.empty_cache()
    
    # Force garbage collection
    import gc
    gc.collect()
        

if __name__ == "__main__":
    main()