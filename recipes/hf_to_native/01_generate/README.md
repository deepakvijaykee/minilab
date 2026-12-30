# 01 Generate with HF model

This recipe generates text through the Hugging Face `generate()` API
rather than through Minilab's own sampler. The point of staging it
between inspection and import is to confirm that a curated preset
produces sensible text in its native runtime before any
weight mapping is attempted. If a preset fails to generate cleanly
here, the problem sits upstream of the importer, not inside it.

```bash
bash recipes/hf_to_native/01_generate/run.sh
```

By default the recipe runs `smollm2-135m-instruct` on `DEVICE=auto`
with the prompt "Explain gravity in one paragraph.", generating up to
128 tokens at `temperature=0.7`, `top_p=0.95`, and `top_k=50`. Any of
these are overridable from the command line:

```bash
MODEL=qwen3-0.6b DEVICE=cuda PROMPT="Solve 12+37." bash recipes/hf_to_native/01_generate/run.sh
```

The `DTYPE` variable is left empty by default, which uses each preset's
default (`float16` for SmolLM2, `bfloat16` for Gemma 3 and Qwen3) on
CUDA and falls back to `float32` on CPU. Setting it (for example
`DTYPE=bfloat16`) is only useful when that automatic choice needs to be
overridden, typically to match the dtype a downstream import or training
run will use. On CUDA runs, the script also prints peak allocated and
reserved memory at the end.
