# 00 Inspect HF model

Prints preset metadata, Hugging Face `config.json` fields, and tokenizer details via `scripts/hf_inspect.py` before downloading model weights.

```bash
bash recipes/hf_to_native/00_inspect/run.sh
```

Defaults are `MODEL=smollm2-135m` and `LOAD=0`. With `LOAD=0`, the script reads only config and tokenizer files so you can check `model_type`, `vocab_size`, and special tokens cheaply. Override `MODEL=` with any curated alias or raw HF repo ID, and set `LOAD=1` to instantiate the weights and measure exact parameter count and memory footprint:

```bash
MODEL=qwen3-0.6b bash recipes/hf_to_native/00_inspect/run.sh
MODEL=smollm2-135m LOAD=1 bash recipes/hf_to_native/00_inspect/run.sh
```
