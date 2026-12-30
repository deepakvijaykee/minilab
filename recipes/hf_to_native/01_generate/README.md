# 01 Generate with HF model

Generates text directly through Transformers' `model.generate()` API via `scripts/hf_generate.py`, giving you a baseline in the model's native runtime before importing weights into Minilab.

```bash
bash recipes/hf_to_native/01_generate/run.sh
```

Defaults are `MODEL=smollm2-135m-instruct`, `PROMPT="Explain gravity in one paragraph."`, `DEVICE=auto`, `DTYPE=""`, `MAX_NEW_TOKENS=128`, `TEMPERATURE=0.7`, `TOP_P=0.95`, and `TOP_K=50`.

```bash
MODEL=qwen3-0.6b DEVICE=cuda PROMPT="Solve 12 + 37." bash recipes/hf_to_native/01_generate/run.sh
```

Leaving `DTYPE` empty uses each preset's default (`float16` for SmolLM2, `bfloat16` for Gemma 3 and Qwen3) on CUDA and falls back to `float32` on CPU. Set `DTYPE` explicitly (such as `DTYPE=bfloat16`) if you want to override it. On CUDA runs, the script also prints peak allocated and reserved memory at the end.
