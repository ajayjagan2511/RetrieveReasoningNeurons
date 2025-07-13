import os
import sys
import shutil
import argparse
import yaml
import site
import logging

logging.basicConfig(level=logging.INFO)

# Dynamically get the site-packages path for the current environment
site_packages = next(p for p in site.getsitepackages() if 'site-packages' in p)
SVAMP_TASK_DIR = os.path.join(site_packages, "lm_eval", "tasks", "svamp")
SVAMP_YAML = os.path.join(SVAMP_TASK_DIR, "svamp.yaml")
SVAMP_PY = os.path.join(SVAMP_TASK_DIR, "svamp.py")
SVAMP_DATA_DIR = os.path.join(SVAMP_TASK_DIR, "data")
SVAMP_DATA_JSONL = os.path.join(SVAMP_DATA_DIR, "SVAMP.jsonl")
INIT_FILE = os.path.join(site_packages, "lm_eval", "tasks", "__init__.py")

PY_TEMPLATE = '''from lm_eval.base import Task
import json
import os
import re

class SVAMP(Task):
    VERSION = 0
    DATASET_PATH = os.path.join(os.path.dirname(__file__), "data", "SVAMP.jsonl")
    DATASET_NAME = None

    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return True

    def has_test_docs(self):
        return False

    def validation_docs(self):
        with open(self.DATASET_PATH, "r", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    def doc_to_text(self, doc):
        # Add a confinement instruction to encourage only the answer
        return f"{doc['Body']}\nQuestion: {doc['Question']}\nAnswer:"

    def doc_to_target(self, doc):
        return str(doc["Answer"])

    def process_results(self, doc, results):
        pred = results[0]
        gold = str(doc["Answer"])
        # Strict: must be in the form '\n#### <ans>' at the end
        strict_ans = self._extract_strict(pred)
        flexible_ans = self._extract_flexible(pred)
        strict = strict_ans == gold
        try:
            flexible = abs(float(flexible_ans) - float(gold)) < 1e-3 if flexible_ans is not None else False
        except Exception:
            flexible = False
        return {"accuracy_strict": strict, "accuracy_flexible": flexible}

    def _extract_strict(self, text):
        # Strict: must be in the form '\n#### <ans>' at the end
        match = re.search(r"\\n####\\s*(-?\\d+(?:\\.\\d+)?)\\s*$", text)
        if match:
            return match.group(1)
        return None

    def _extract_flexible(self, text):
        # Flexible: last number anywhere in the output
        matches = re.findall(r"-?\\d+(?:\\.\\d+)?", text)
        if matches:
            return matches[-1]
        return None
'''

YAML_TEMPLATE = {
    'include': '_multiple_choice_template_yaml',
    'task': 'svamp',
    'dataset_path': SVAMP_DATA_DIR,
    'dataset_name': None,
    'output_type': 'generate_until',
    'generation_kwargs': {'max_tokens': 1024}
}

def add_to_init():
    with open(INIT_FILE, 'r') as f:
        lines = f.readlines()
    # Add import if not present
    import_line = 'from .svamp.svamp import SVAMP\n'
    if import_line not in lines:
        # Insert after last import
        for i, line in enumerate(lines):
            if line.startswith('from .'):
                last_import = i
        lines.insert(last_import + 1, import_line)
    # Add to TASK_REGISTRY if not present
    for i, line in enumerate(lines):
        if 'TASK_REGISTRY' in line:
            reg_idx = i
            break
    else:
        raise RuntimeError('TASK_REGISTRY not found in __init__.py')
    if '"svamp": SVAMP' not in ''.join(lines):
        # Insert before closing }
        for j in range(reg_idx, len(lines)):
            if lines[j].strip().endswith('}'):  # end of dict
                lines.insert(j, '    "svamp": SVAMP,\n')
                break
    with open(INIT_FILE, 'w') as f:
        f.writelines(lines)

def remove_from_init():
    with open(INIT_FILE, 'r') as f:
        lines = f.readlines()
    lines = [l for l in lines if 'from .svamp.svamp import SVAMP' not in l]
    in_registry = False
    new_lines = []
    for l in lines:
        if 'TASK_REGISTRY' in l:
            in_registry = True
        if in_registry and '"svamp": SVAMP' in l:
            continue
        if in_registry and l.strip().endswith('}'):
            in_registry = False
        new_lines.append(l)
    with open(INIT_FILE, 'w') as f:
        f.writelines(new_lines)

def create_svamp(input_path):
    os.makedirs(SVAMP_DATA_DIR, exist_ok=True)
    shutil.copy(input_path, SVAMP_DATA_JSONL)
    with open(SVAMP_PY, 'w') as f:
        f.write(PY_TEMPLATE)
    with open(SVAMP_YAML, 'w') as f:
        yaml.dump(YAML_TEMPLATE, f, default_flow_style=False, sort_keys=False)
    add_to_init()
    logging.info('SVAMP harness task created.')

def destroy_svamp():
    if os.path.exists(SVAMP_TASK_DIR):
        shutil.rmtree(SVAMP_TASK_DIR)
    remove_from_init()
    logging.info('SVAMP harness task removed.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['create', 'destroy'], required=True)
    parser.add_argument('--input_path', type=str, help='Path to SVAMP.jsonl (required for create)')
    args = parser.parse_args()
    if args.mode == 'create':
        if not args.input_path or not os.path.exists(args.input_path):
            logging.error('input_path must be provided and exist for create mode')
            sys.exit(1)
        create_svamp(args.input_path)
    elif args.mode == 'destroy':
        destroy_svamp()

if __name__ == '__main__':
    main()
