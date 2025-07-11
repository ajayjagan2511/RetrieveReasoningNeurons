# Setup Instructions for vLLM max_tokens Override

## Problem

When using vLLM with lm-evaluation-harness, setting `generation_kwargs.max_tokens` in the YAML and also passing `max_tokens` via the backend can cause the following error:

```
TypeError: VLLM._model_generate() got multiple values for keyword argument 'max_tokens'
```

## Solution

To allow overriding `max_tokens` via the YAML without error, you must patch the backend:

### 1. Edit the vLLM backend file

Open:
```
<your_env>/lib/python3.12/site-packages/lm_eval/models/vllm_causallms.py
```

### 2. In the `generate_until` method, before calling `_model_generate`, add:

```python
# Remove duplicate max_tokens if present in kwargs
if 'max_tokens' in kwargs:
    kwargs.pop('max_tokens')
```

So the call looks like:

```python
cont = self._model_generate(
    requests=context_encoding,
    generate=True,
    max_tokens=max_gen_toks,
    stop=until,
    **kwargs,
)
```

### 3. Now you can safely set `generation_kwargs.max_tokens` in your YAML for vLLM.

---

**Note:** This patch is required until the upstream harness or vLLM backend handles this case natively.
