# Hugging Face to native recipes

Tiny from-scratch models in [`recipes/local_training/`](../local_training/README.md) make every stage of the pipeline easy to inspect, yet preference fine-tuning and RLVR behave very differently on a model that already knows general language and basic math. This track imports curated sub-1B Hugging Face checkpoints into Minilab's native `GPT` format so you can run the exact same SFT, Direct Alignment, and RLVR trainers on real pretrained weights.

Install the dataset and Hugging Face extras first:

```bash
python -m pip install -e ".[data,hf]"
```

When `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, and `TRANSFORMERS_CACHE` are unset, the scripts cache downloads under `.cache/huggingface/` inside the repository so runs stay self-contained.

## Curated presets

Every script accepts either a preset alias below or a raw Hugging Face repository ID (`python scripts/hf_inspect.py --list-presets` prints the same table):

| Alias | Hugging Face repo | Size | Default dtype | Role |
|---|---|---:|---|---|
| `smollm2-135m` | `HuggingFaceTB/SmolLM2-135M` | 135M | `float16` | smallest pretrained baseline |
| `smollm2-135m-instruct` | `HuggingFaceTB/SmolLM2-135M-Instruct` | 135M | `float16` | tiny instruct baseline |
| `gemma3-270m` | `google/gemma-3-270m` | 270M | `bfloat16` | small modern pretrained baseline |
| `gemma3-270m-it` | `google/gemma-3-270m-it` | 270M | `bfloat16` | small modern instruct baseline |
| `smollm2-360m` | `HuggingFaceTB/SmolLM2-360M` | 360M | `float16` | lightweight pretrained baseline |
| `smollm2-360m-instruct` | `HuggingFaceTB/SmolLM2-360M-Instruct` | 360M | `float16` | lightweight instruct baseline |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | 0.6B | `bfloat16` | main sub-1B instruct baseline |
| `qwen3-0.6b-base` | `Qwen/Qwen3-0.6B-Base` | 0.6B | `bfloat16` | main sub-1B pretrained baseline |

## Workflow and sequential chaining

Run the stages from the repository root:

```bash
# Quick checks in Transformers' own runtime
bash recipes/hf_to_native/00_inspect/run.sh
bash recipes/hf_to_native/01_generate/run.sh

# Convert to native GPT format, then run native post-training
bash recipes/hf_to_native/02_import/run.sh
bash recipes/hf_to_native/03_sft_imported/run.sh
bash recipes/hf_to_native/04_preference_imported/run.sh
bash recipes/hf_to_native/05_grpo_imported/run.sh
```

Unlike `recipes/local_training/` (where preference fine-tuning and GRPO both branch from SFT), these recipes chain sequentially by default: `02_import -> 03_sft_imported -> 04_preference_imported (SimPO) -> 05_grpo_imported`. If you change `MAX_STEPS` or `ALGORITHM` earlier—or want stage 05 to start straight from SFT—pass `SFT_CHECKPOINT=...` to stage 04 or `POLICY_CHECKPOINT=...` to stage 05.

You can also call the inspection and generation CLIs directly:

```bash
python scripts/hf_inspect.py --model smollm2-135m
python scripts/hf_inspect.py --model smollm2-135m --load
python scripts/hf_generate.py --model smollm2-135m-instruct --prompt "Explain gravity in one paragraph." --device cuda
```

## Import compatibility

Stages `00_inspect` and `01_generate` work with every preset in the table.

`scripts/import_hf.py` natively converts Llama-compatible SmolLM2 checkpoints and dense Qwen3 checkpoints (preserving Qwen3's explicit attention head dimension and per-head Q/K normalization, checked with `--verify` fp32 logit comparisons). Qwen3 requires `transformers>=4.51`:

```bash
MODEL=qwen3-0.6b DEVICE=cpu bash recipes/hf_to_native/02_import/run.sh
```

Gemma 3 remains inspection/generation-only and is rejected upfront by `_native_config` in `scripts/import_hf.py` until its weight mapping is implemented and verified.

## Chat templates, EOS handling, and cold-start format SFT

Post-training an imported instruction model relies on keeping its chat template intact. Minilab saves the Hugging Face tokenizer alongside the checkpoint (`hf_tokenizer/`) and applies that chat template during SFT, preference fine-tuning, and generation: loss is computed only on assistant response tokens (including the end-of-turn token), while ordinary `encode()` calls remain plain text. For exact-format Qwen3 runs, non-thinking mode stays enabled so the model does not emit reasoning prose before Python code or `<tool_call>` JSON, and multi-turn tool examples rebuild the full `user -> assistant -> tool -> assistant` transcript.

Ordinary generation also stops on the tokenizer's saved EOS token. That matters especially for raw Python repair tasks, which have no closing XML or JSON tag and would otherwise keep generating into a second turn.

When running cold-start SFT for code or tool-use RLVR, pass `--dataset structured_output` (and optionally `--structured-curriculum`) to `scripts/sft.py`. Unlike Alpaca loading, it drops any example that would be truncated so the model never trains on incomplete closing tags. Before launching group-based RLVR, confirm the SFT checkpoint produces mixed-reward groups, since all-zero groups yield zero variance and zero gradient (see [`research/README.md`](../../research/README.md) for the full Qwen3-0.6B study).
