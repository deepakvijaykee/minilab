# Hugging Face to native recipes

This track converts small pretrained Hugging Face causal language models into Minilab's native GPT checkpoint format so you can run the exact same SFT, preference, and RLVR trainers used by `recipes/local_training/`. That makes it straightforward to compare post-training on a real pretrained model against tiny from-scratch runs under identical code.

Install the dataset and Hugging Face extras first:

```bash
python -m pip install -e ".[data,hf]"
```

If none of `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, or `TRANSFORMERS_CACHE` is set, Minilab caches downloads under `.cache/huggingface/` inside the repository so runs stay self-contained.

## Curated presets

Every HF script accepts either a preset alias below or a raw Hugging Face repo ID (`python scripts/hf_inspect.py --list-presets` prints the same table):

| Alias | Hugging Face repo | Params | Default dtype | Role |
| --- | --- | ---: | --- | --- |
| `smollm2-135m` | `HuggingFaceTB/SmolLM2-135M` | 135M | `float16` | smallest pretrained baseline |
| `smollm2-135m-instruct` | `HuggingFaceTB/SmolLM2-135M-Instruct` | 135M | `float16` | tiny instruct baseline |
| `gemma3-270m` | `google/gemma-3-270m` | 270M | `bfloat16` | small modern pretrained baseline |
| `gemma3-270m-it` | `google/gemma-3-270m-it` | 270M | `bfloat16` | small modern instruct baseline |
| `smollm2-360m` | `HuggingFaceTB/SmolLM2-360M` | 360M | `float16` | lightweight pretrained baseline |
| `smollm2-360m-instruct` | `HuggingFaceTB/SmolLM2-360M-Instruct` | 360M | `float16` | lightweight instruct baseline |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | 0.6B | `bfloat16` | sub-1B instruct baseline |
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` | 0.6B | `bfloat16` | sub-1B pretrained baseline |

## Workflow

Run from the repository root:

```bash
# Optional checks in Transformers' own runtime
bash recipes/hf_to_native/00_inspect/run.sh
bash recipes/hf_to_native/01_generate/run.sh

# Import to native Minilab format, then run native post-training
bash recipes/hf_to_native/02_import/run.sh
bash recipes/hf_to_native/03_sft_imported/run.sh
bash recipes/hf_to_native/04_preference_imported/run.sh
bash recipes/hf_to_native/05_grpo_imported/run.sh
```

Unlike `recipes/local_training/` (where both preference tuning and GRPO branch from SFT), this track chains sequentially by default: `02_import -> 03_sft_imported -> 04_preference_imported (SimPO) -> 05_grpo_imported`. If you change `MAX_STEPS` or `ALGORITHM` in an earlier step (or want recipe `05` to start directly from SFT), pass `SFT_CHECKPOINT=...` to recipe `04` or `POLICY_CHECKPOINT=...` to recipe `05`.

You can also call the inspection and generation scripts directly:

```bash
python scripts/hf_inspect.py --model smollm2-135m
python scripts/hf_inspect.py --model smollm2-135m --load
python scripts/hf_generate.py --model smollm2-135m-instruct --prompt "Explain gravity in one paragraph." --device cuda
```

## Import compatibility

`00_inspect` and `01_generate` work with every preset in the table.

`scripts/import_hf.py` currently converts Llama-compatible checkpoints that use SiLU MLPs, no attention or MLP biases, and tied input/output embeddings. The SmolLM2 presets meet these requirements and run end to end through SFT, preference tuning, and GRPO. Qwen3 and Gemma 3 are rejected by `_native_config` in `scripts/import_hf.py` until their architectural differences and weight mappings are added and verified.
