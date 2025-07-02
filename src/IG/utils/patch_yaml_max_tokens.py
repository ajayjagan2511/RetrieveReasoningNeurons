import yaml
import sys

def patch_yaml_max_tokens(yaml_path, max_tokens, remove=False):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    if 'generation_kwargs' not in data or not isinstance(data['generation_kwargs'], dict):
        data['generation_kwargs'] = {}
    if remove:
        data['generation_kwargs'].pop('max_tokens', None)
    else:
        data['generation_kwargs']['max_tokens'] = int(max_tokens)
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)

if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3] == 'remove':
        patch_yaml_max_tokens(sys.argv[1], sys.argv[2], remove=True)
    else:
        patch_yaml_max_tokens(sys.argv[1], sys.argv[2])
