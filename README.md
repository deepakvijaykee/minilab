# Minilab

Minilab is a single-GPU PyTorch lab for pretraining and post-training small GPT language models. Everything runs on one modular `GPT` model whose components—attention, position encoding, normalization, feed-forward or MoE layers, residual connections, LoRA adapters, and optimizers—can be swapped through CLI flags and registries. Keeping the whole stack in one codebase makes it easy to change a single architectural or post-training variable and inspect every rollout, metric, and checkpoint on a laptop or workstation GPU.

The repository follows the standard post-training progression across three parts:

1. **From-scratch local pipeline ([`recipes/local_training/`](recipes/local_training/README.md)):** train a tokenizer, pretrain a tiny GPT base model, run Supervised Fine-Tuning (SFT), compare Direct Alignment Algorithms (DPO, SimPO, ORPO, KTO, and variants) with online Reinforcement Learning with Verifiable Rewards (RLVR), and evaluate all stages side by side.
2. **Imported Hugging Face baselines ([`recipes/hf_to_native/`](recipes/hf_to_native/README.md)):** convert curated SmolLM2 and dense Qwen3 checkpoints into Minilab's native format so real pretrained models run through the exact same SFT, preference fine-tuning, and RLVR trainers.
3. **Controlled RLVR study ([`research/README.md`](research/README.md)):** a multi-seed study on Qwen3-0.6B solving a two-step calculator task, testing cold-start SFT, catastrophic forgetting, rollout budgets, and GRPO vs. Dr. GRPO normalization.

## Install

Minilab requires Python 3.10+ and installs PyTorch, NumPy, `regex`, `tqdm`, and `pyyaml`:

```bash
python -m pip install -e ".[data,dev]"
```

Optional extras add dependencies for specific workflows:

- `data`: Hugging Face `datasets` for TinyStories, Alpaca, HH-RLHF, UltraFeedback, and GSM8K.
- `hf`: `transformers` (>= 4.51), `huggingface_hub`, and `safetensors` for inspecting, generating from, and importing HF checkpoints.
- `flash` (or `triton`): `triton` for the in-repo CUDA flash attention backend.
- `logging`: `aim` for experiment tracking.
- `reasoning`: `reasoning-gym` for procedural reasoning tasks.
- `dev`: `pytest` and `ruff`.

## Track 1: From-scratch local pipeline

The six scripts in [`recipes/local_training/`](recipes/local_training/README.md) run an end-to-end pass from tokenizer training through evaluation:

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

Default budgets finish in minutes on an 8 GB GPU. Override `PRESET`, `MAX_STEPS`, `MAX_EXAMPLES`, `BATCH_SIZE`, or `SEQ_LEN` for longer runs.

| Preset | Dim | Layers | Heads | Context | Params (4k vocab) | Typical use |
|---|---:|---:|---:|---:|---:|---|
| `gpt-10m` | 256 | 6 | 8 | 512 | 7.3M | quick local runs across all six stages |
| `gpt-25m` | 384 | 8 | 8 | 512 | 20.5M | coherent TinyStories models and alignment tests |
| `gpt-60m` | 512 | 12 | 8 | 1024 | 52.4M | larger single-GPU runs with extra VRAM |

At small widths, vocabulary size has a large effect on parameter count. Even though input embeddings and `lm_head` share weights, increasing the vocabulary from 4,096 to 16,384 tokens lifts `gpt-10m` (`dim=256`) from 7.34M to 10.49M parameters (adding roughly 3.1M to 6.3M parameters across the three presets).

Running the full pipeline at small scale makes three post-training behaviors easy to see. First, pretraining sets the base model's capability: `gpt-10m` over 1,000 steps learns short-range phrasing, while coherent TinyStories narratives appear around `gpt-25m` at ~3,000 steps. Second, during SFT and preference fine-tuning, chat and prompt-response formatting adapt much faster than factual accuracy—a small model learns how to format answers long before it has the capacity to store world facts. Third, group-based RLVR algorithms such as GRPO compute advantages by comparing $G$ completions for each prompt; if the SFT policy never produces a parseable answer, every rollout gets reward 0, group variance is 0, and gradients vanish until SFT is trained further.

Stages 01 through 04 print an upfront estimate with `scripts/estimate_vram.py`, and every trainer writes `run_metrics.json` to both its final checkpoint directory and save root with wall time, throughput, and PyTorch peak CUDA memory (`max_memory_allocated_gb`, `max_memory_reserved_gb`):

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

## Track 2: Imported Hugging Face baselines and LoRA

To study post-training without tiny-model capacity limits, [`recipes/hf_to_native/`](recipes/hf_to_native/README.md) converts curated SmolLM2 and dense Qwen3 checkpoints into Minilab's native `GPT` format—including Qwen3's explicit attention head dimension and per-head Q/K normalization—and checks that fp32 logits match the Hugging Face model before training starts.

Import Qwen3-0.6B and train native query/value LoRA adapters:

```bash
python scripts/import_hf.py \
  --model qwen3-0.6b \
  --save-dir checkpoints/imported/qwen3-0.6b \
  --max-seq-len 512 \
  --device cpu \
  --verify

python scripts/sft.py \
  --tokenizer checkpoints/imported/qwen3-0.6b/tokenizer.json \
  --checkpoint checkpoints/imported/qwen3-0.6b \
  --lora-rank 8 \
  --lora-alpha 16
```

Imported instruction tokenizers apply their saved chat template during SFT, preference fine-tuning, and generation so supervised loss is computed only on assistant response tokens (including the end-of-turn token), while plain `encode()` calls remain raw text. For cold-start SFT on raw Python repair, `<tool_call>` JSON, and `<answer>` tags before RLVR, use `--dataset structured_output` (selecting `basic`, `hard`, `chain_weighted`, `two_tool`, `replay_balanced`, or `canonical_replay` via `--structured-curriculum`):

```bash
python scripts/sft.py \
  --dataset structured_output \
  --structured-curriculum canonical_replay \
  --tokenizer checkpoints/imported/qwen3-0.6b/tokenizer.json \
  --checkpoint checkpoints/imported/qwen3-0.6b \
  --save-dir checkpoints/imported/qwen3-0.6b-structured-sft \
  --lora-rank 4 \
  --lora-alpha 8 \
  --max-steps 100
```

You can also run the deterministic single- or two-turn calculator RLVR tasks directly through `scripts/grpo.py`:

```bash
python scripts/grpo.py \
  --algorithm agentic_turn \
  --task agentic_calculator \
  --tokenizer checkpoints/local_training/tokenizer.json \
  --checkpoint checkpoints/local_training/sft/step_500 \
  --save-dir checkpoints/agentic_turn \
  --max-steps 10 \
  --batch-size 1 \
  --num-generations 4
```

## Direct CLI usage and online RL

Every recipe wraps standalone scripts under `scripts/`. Training scripts support exact continuation with `--resume-from` and verify tokenizer hashes and critical config fields before loading optimizer and dataloader state.

```bash
# Tokenizer and pretraining
python scripts/train_tokenizer.py --dataset tinystories --save tokenizer.json
python scripts/pretrain_lm.py --tokenizer tokenizer.json --preset gpt-10m

# SFT and Direct Alignment Algorithms (dpo, ipo, cpo, simpo, orpo, repo, kto)
python scripts/sft.py --tokenizer tokenizer.json --checkpoint checkpoints/lm/step_5000
python scripts/preference.py --algorithm dpo --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000

# Online RLVR (GSM8K) and sampling
python scripts/grpo.py --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000
python scripts/generate.py --tokenizer tokenizer.json --checkpoint checkpoints/grpo/step_500 --prompt "Solve 12 + 30."

# Inspect or import a curated Hugging Face model
python scripts/hf_inspect.py --model smollm2-135m
python scripts/import_hf.py --model smollm2-135m --save-dir checkpoints/imported/smollm2-135m --verify
```

`scripts/grpo.py` runs online RL across standard policy-gradient methods—`ppo`, `grpo`, `drgrpo`, `grpo_lite`, `dapo`, `gspo`, and `rloo`—plus multi-turn trainers (`agentic_turn`, `agentic_trajectory`, with `--agentic-advantage-estimator` and `--agentic-loss-normalizer` for GRPO vs. Dr. GRPO ablations) and experimental sequence-level variants (`tpo`, `vpo`, `dg`, `aspo`). Putting them behind one CLI lets you compare algorithms on the same starting policy $\pi_{\mathrm{ref}}$ and verifier—for example, comparing GRPO (group-standardized advantages, normalizing each completion $y_i$ by its length $\lvert y_i \rvert$) against Dr. GRPO (mean-centered advantages, normalizing by the fixed maximum generation length $L_{\max}$).

Alongside GSM8K and `reasoning_gym`, `scripts/grpo.py` includes deterministic verifier tasks (`format_answer`, `mini_arithmetic`, `tool_call_json`, `tiny_code_repair`, and `verifier_hacking_code_repair`) and the calculator tool-use tasks (`agentic_calculator`, `calculator_trajectory`) that require no external dataset download:

```bash
python scripts/grpo.py \
  --algorithm tpo \
  --task format_answer \
  --tokenizer tokenizer.json \
  --checkpoint checkpoints/sft/step_500 \
  --rl-metrics-every 1 \
  --rl-trace-samples 8
```

Per-step RL metrics are written to `online_rl_metrics.jsonl`. Setting `--rl-trace-samples` also writes sampled rollouts to `trajectories.jsonl` so you can read model completions directly when diagnosing a run.

## Swappable GPT components

All architectural and optimization options run on the same `GPT` model and `GPTConfig`:

- **Attention:** standard multi-head, multi-query, and grouped-query attention (`mha`, `mqa`, `gqa`, plus QK-Norm, gated, partial-RoPE, and KV-tied variants), sliding-window and sparse attention (`sliding_window`, `block_sparse`, `learned_block_gqa` with optional cross-layer index sharing via `--sparse-index-share-interval`, `lighthouse_mha`, `iha`), compressed/latent attention (`csa`, `hca`, `mla`), and linear/recurrent attention (`cosformer`, `lightning`, `gated_deltanet`, `gated_deltanet2`), running on `sdpa`, `flash_ref`, or the Triton `flash` backend.
- **Position encodings:** `rope`, `yarn_rope`, `proportional_rope`, `alibi`, `t5_relative`, `kerple_log`, `kerple_power`, `learned`, `sinusoidal`, and `none` (NoPE).
- **Normalization, FFNs, and MoE:** `rmsnorm`, `zero_centered_rmsnorm`, and `layernorm` (pre- or `--post-norm`); dense FFNs (`swiglu`, `gelu`, `gelu_tanh`, `geglu`, `reglu`, `situ_glu`); and MoE layers (`moe`, `switch_moe`, `mixtral_moe`, `expert_choice_moe`, `deepseek_moe`, `qwen3_next_moe`, `aux_free_moe`, `quantile_moe`, `base_moe`, `gemma4_moe`).
- **Residual connections:** standard `residual`, Hyper-Connections (`hc`), Manifold Hyper-Connections (`mhc`), and Attention Residuals (`attnres`).
- **Optimizers, schedules, and auxiliary objectives:** `adamw`, `lion`, `muon` (with optional `--muon-per-head`), `soft_muon`, and `kl_shampoo`; `cosine`, `linear`, `constant`, and `wsd` learning-rate schedules; plus gradient checkpointing, QK-Clip, multi-token prediction (MTP), LayerSkip, future summary, Jacobi forcing, and token superposition.
- **Decoding (`scripts/generate.py`):** autoregressive (`ar`), MTP speculative (`mtp_speculative`, `mtp_speculative_cached`, `mtp_tree`), self-speculative (`self_speculative`, `self_speculative_shared`), and `jacobi`.

Single-axis comparison scripts live under `scripts/compare_attention.py`, `scripts/compare_position.py`, `scripts/compare_connection.py`, and `scripts/compare_mtp.py`.

## Track 3: Controlled study on Qwen3-0.6B

[`research/README.md`](research/README.md) documents a controlled RLVR study on Qwen3-0.6B solving a two-step calculator task using Minilab's native import, LoRA, cold-start SFT, and multi-turn RL stack.

The study separates four issues that are easy to confuse when an RLVR run stalls. First, out of the box the imported 0.6B model produced coherent tool-like text yet scored `0.0%` exact-match accuracy on single-tool prompts, leaving every group with zero variance and zero gradient; brief format SFT created reward variance, after which online training reward beat a matched `lr=0` control on a harder suite while held-out accuracy dropped (`-4.2 pp` across three seeds). Second, single-turn SFT failed even on seen training prompts because it omitted the returned output of the first tool; switching to multi-turn trajectories raised two-tool accuracy by `+70.8 pp` across three seeds, and weighting replay toward earlier skills kept forgetting inside a `-5 pp` tolerance on a held-out 576-evaluation retention check. Third, once both held, a 20-step RLVR block from SFT step 50 beat matched `lr=0` controls in all five seeds by `+20.3 pp` on average (95% CI `[+3.1, +37.6]`) with zero forgetting, while SFT step 25 also learned (`+6.3 pp`, with one retention regression), showing that the apparent starting threshold moves with the rollout budget. Finally, crossing GRPO and Dr. GRPO advantage and length normalization replicated positive learning in all four combinations (`+17.2` to `+22.2 pp`), while Dr. GRPO shortened mean held-out completions by `5.3` tokens (95% CI `[-10.2, -0.4]`) at identical `pass@4` without separating accuracy.

## Repository layout

- `minilab/models/`: `GPT`, `GPTConfig`, and shared transformer helpers (`gpt.py`, `transformer_utils.py`).
- `minilab/nn/`: attention modules (standard, sparse, compressed, latent, linear, Triton), position encodings, norms, FFNs, MoE routers, residual connections, optimizers, and LoRA.
- `minilab/tokenizers/`: byte, character, BPE, unigram, WordPiece, and Hugging Face tokenizer wrappers.
- `minilab/trainer.py`, `minilab/alignment.py`, `minilab/preference_alignment.py`, `minilab/online_rl.py`, `minilab/agentic_lanes.py`: pretraining, SFT, preference fine-tuning, and online RL trainers.
- `minilab/data.py`, `minilab/tasks/`, `minilab/verifiers.py`: dataset loaders (TinyStories, Alpaca, HH-RLHF, UltraFeedback, GSM8K), `agentic_calculator`, `structured_output`, `verifier_toys`, `reasoning_gym`, and verifiers.
- `minilab/generation.py`, `minilab/evaluation.py`, `minilab/evalbench.py`, `minilab/diagnostics.py`, `minilab/rl_diagnostics.py`: decoding, evaluation, VRAM/FLOPs estimation, and RL logging.
- `minilab/presets.py`, `minilab/hf_presets.py`, `minilab/hf_cache.py`, `minilab/base.py`, `minilab/config.py`, `minilab/checks.py`, `minilab/losses.py`, `minilab/registry.py`: shared utilities and presets.
- `scripts/`: training, evaluation, generation, HF inspection/import, VRAM estimation, generation benchmarking (`benchmark_generation.py`), and component comparisons (`compare_*.py`).
- `recipes/`: runnable workflows under [`recipes/local_training/`](recipes/local_training/README.md) and [`recipes/hf_to_native/`](recipes/hf_to_native/README.md).
- `research/`: full experimental report and figures in [`research/README.md`](research/README.md).

## Verification

```bash
python -m compileall -q minilab scripts
```

Checkpoints, run outputs, and local Hugging Face caches (`.cache/huggingface/`) are excluded from git.
