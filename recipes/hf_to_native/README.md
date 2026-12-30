# Hugging Face to native recipes

These recipes import curated sub-1B Hugging Face causal language models into Minilab's native `GPT` checkpoint format so you can run the exact same SFT, preference, and RLVR trainers used by [`recipes/local_training/`](../local_training/README.md).

Install the dataset and Hugging Face extras first:

```bash
python -m pip install -e ".[data,hf]"
```

If `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, and `TRANSFORMERS_CACHE` are all unset, the HF scripts cache downloads under `.cache/huggingface/` inside the repository so runs stay self-contained.

## Curated presets

Every script accepts either a preset alias below or a raw Hugging Face repo ID (`python scripts/hf_inspect.py --list-presets` prints the same list):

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

## Workflow

Run from the repository root:

```bash
# Optional checks in Transformers' own runtime
bash recipes/hf_to_native/00_inspect/run.sh
bash recipes/hf_to_native/01_generate/run.sh

# Import to native format, then run native post-training
bash recipes/hf_to_native/02_import/run.sh
bash recipes/hf_to_native/03_sft_imported/run.sh
bash recipes/hf_to_native/04_preference_imported/run.sh
bash recipes/hf_to_native/05_grpo_imported/run.sh
```

Unlike `recipes/local_training/` (where preference tuning and GRPO both branch from SFT), these recipes chain sequentially by default: `02_import -> 03_sft_imported -> 04_preference_imported (SimPO) -> 05_grpo_imported`. If you change `MAX_STEPS` or `ALGORITHM` earlier—or want stage 05 to start straight from SFT—pass `SFT_CHECKPOINT=...` to stage 04 or `POLICY_CHECKPOINT=...` to stage 05.

You can also invoke the inspection and generation scripts directly:

```bash
python scripts/hf_inspect.py --model smollm2-135m
python scripts/hf_inspect.py --model smollm2-135m --load
python scripts/hf_generate.py --model smollm2-135m-instruct --prompt "Explain gravity in one paragraph." --device cuda
```

## Import compatibility

Stages `00_inspect` and `01_generate` work with every preset in the table.

`scripts/import_hf.py` natively converts Llama-compatible SmolLM2 models and dense Qwen3 models (preserving Qwen3's explicit attention head dimension and per-head Q/K normalization, checked with `--verify`). Qwen3 requires `transformers>=4.51`:

```bash
MODEL=qwen3-0.6b DEVICE=cpu bash recipes/hf_to_native/02_import/run.sh
```

Gemma 3 remains inspection/generation-only and is rejected upfront by `_native_config` in `scripts/import_hf.py` until a verified weight mapping is added.

## Chat templates, EOS handling, and structured SFT

Imported instruction tokenizers carry their upstream chat template. At the supervised-training and generation boundaries, Minilab applies that template so SFT and preference losses land only on assistant response tokens (including the upstream turn terminator), while plain `encode()` calls stay raw text. Exact-output Qwen3 runs enable non-thinking mode so the model does not emit a reasoning prefix before a strict code or tool envelope, and multi-turn agentic examples reconstruct the full `user -> assistant -> environment -> assistant` context.

Ordinary generation also stops on the tokenizer's saved EOS token, which prevents raw-code completions (which have no closing XML/JSON tag) from continuing into a second turn.

To train exact raw-Python, tool-call, and final-answer envelopes before running RL, use `scripts/sft.py --dataset structured_output`. That loader drops examples that would be truncated so the model never learns a broken closing tag. Before launching group-relative RL, confirm the policy produces mixed-reward groups; all-zero groups give zero advantage and zero gradient.
