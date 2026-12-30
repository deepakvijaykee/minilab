# 00 Inspect HF model

Prints preset metadata, Hugging Face config fields, and tokenizer details for a curated model using `scripts/hf_inspect.py`.

```bash
bash recipes/hf_to_native/00_inspect/run.sh
```

Defaults are `MODEL=smollm2-135m` and `LOAD=0`. With `LOAD=0`, the script reads only `config.json` and tokenizer files without downloading or instantiating model weights, so you can check `model_type`, `vocab_size`, and special tokens first. Pass any curated alias (or raw HF repo ID) via `MODEL=`, and set `LOAD=1` to load the weights and report exact parameter count and parameter+buffer memory:

```bash
MODEL=qwen3-0.6b bash recipes/hf_to_native/00_inspect/run.sh
MODEL=smollm2-135m LOAD=1 bash recipes/hf_to_native/00_inspect/run.sh
```
