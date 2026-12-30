# Minilab

Minilab is a single-GPU PyTorch laboratory for studying language model pretraining, post-training, and reinforcement learning from verifiable rewards (RLVR). Every experiment runs on one modular `GPT` implementation whose internals—attention, positional encoding, normalization, feed-forward or MoE blocks, residual connections, LoRA adapters, and optimizers—swap through string registries and CLI flags. Keeping everything inside one codebase lets you isolate a single architectural or algorithmic variable and inspect every rollout, metric, and checkpoint on a laptop or workstation GPU.

The repository is organized as a three-part progression. You can start from zero with tiny from-scratch models to watch how pretraining, SFT, offline preference tuning, and online RL reshape a distribution step by step ([`recipes/local_training/`](recipes/local_training/README.md)). You can then bring real sub-1B Hugging Face checkpoints (SmolLM2 and dense Qwen3) into the exact same native format to separate small-capacity limits from post-training behavior ([`recipes/hf_to_native/`](recipes/hf_to_native/README.md)). Finally, [`research/README.md`](research/README.md) puts that stack to work in a controlled study on Qwen3-0.6B, mapping when verifier-guided RL genuinely improves a small tool-using model and when it stalls or misleads.

## Install

Minilab targets Python 3.10+ and installs PyTorch, NumPy, `regex`, `tqdm`, and `pyyaml`:

```bash
python -m pip install -e ".[data,dev]"
```

Optional extras stay scoped to specific workflows:

- `data`: Hugging Face `datasets` for TinyStories, Alpaca, HH-RLHF, UltraFeedback, and GSM8K.
- `hf`: `transformers` (>= 4.51), `huggingface_hub`, and `safetensors` for inspecting, sampling from, and importing HF checkpoints.
- `flash` (or `triton`): `triton` for the in-repo CUDA flash attention backend.
- `logging`: `aim` for experiment tracking.
- `reasoning`: `reasoning-gym` for procedural reasoning tasks.
- `dev`: `pytest` and `ruff`.

## Track 1: From-scratch local pipeline

The six scripts in [`recipes/local_training/`](recipes/local_training/README.md) run a complete pipeline from a blank tokenizer through pretraining, SFT, preference optimization, RLVR, and side-by-side evaluation:

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

Default budgets finish in minutes on an 8 GB GPU and accept environment overrides (`PRESET`, `MAX_STEPS`, `MAX_EXAMPLES`, `BATCH_SIZE`, `SEQ_LEN`) when you want a longer run.

| Preset | Dim | Layers | Heads | Context | Params (4k vocab) | Typical use |
|---|---:|---:|---:|---:|---:|---|
| `gpt-10m` | 256 | 6 | 8 | 512 | 7.3M | fast iteration through all six stages |
| `gpt-25m` | 384 | 8 | 8 | 512 | 20.5M | coherent TinyStories runs and alignment studies |
| `gpt-60m` | 512 | 12 | 8 | 1024 | 52.4M | larger single-GPU experiments with extra headroom |

At laptop width, vocabulary size is a primary lever on parameter count. Even though input token embeddings and `lm_head` share weights, expanding from the default 4,096-token BPE vocabulary to 16,384 tokens lifts `gpt-10m` (`dim=256`) from 7.34M to 10.49M parameters (and adds roughly 3.1M to 6.3M parameters across the three presets).

Running the full chain at small scale surfaces three behaviors that reappear at much larger sizes. First, pretraining sets the support everything downstream can work with: `gpt-10m` over 1,000 steps fits local phrasing, while narrative coherence on TinyStories appears around `gpt-25m` trained for ~3,000 steps. Second, during SFT and preference tuning, response format adapts well before factual content—a few thousand examples easily reweight Q&A scaffolding tokens, whereas world knowledge requires pretraining capacity. Third, group-relative RL needs reward contrast to move: if the SFT policy never emits a parseable answer, every rollout scores zero, every centered advantage vanishes, and the fix belongs upstream in SFT before tuning RL knobs.

Stages 01 through 04 print an upfront estimate with `scripts/estimate_vram.py`, and every trainer writes `run_metrics.json` to both its final checkpoint directory and save root with wall time, throughput, and PyTorch peak CUDA memory (`max_memory_allocated_gb`, `max_memory_reserved_gb`):

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

## Track 2: Imported Hugging Face baselines and LoRA

Tiny models expose pipeline mechanics cleanly, yet many alignment questions require a base model that already carries strong language and reasoning priors. [`recipes/hf_to_native/`](recipes/hf_to_native/README.md) converts curated SmolLM2 and dense Qwen3 checkpoints into Minilab's native `GPT` format—including Qwen3's explicit attention head dimension and per-head Q/K normalization—and verifies fp32 logit parity against the source model before any training begins.

Import Qwen3-0.6B and attach native Q/V LoRA adapters:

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

Imported instruction tokenizers preserve their upstream chat template so supervised losses mask prompt tokens and cover assistant responses through the turn terminator, while plain `encode()` calls remain raw text. To teach strict raw-code, tool-call, and final-answer envelopes before online RL, pass `--dataset structured_output` (selecting from curricula `basic`, `hard`, `chain_weighted`, `two_tool`, `replay_balanced`, or `canonical_replay` via `--structured-curriculum`):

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

You can then run deterministic single- or two-turn calculator RL directly through `scripts/grpo.py`:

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

Every recipe wraps standalone scripts under `scripts/`. Training scripts support exact continuation via `--resume-from` and validate tokenizer hashes alongside resume-critical config fields before restoring optimizer and dataloader state.

```bash
# Tokenizer and pretraining
python scripts/train_tokenizer.py --dataset tinystories --save tokenizer.json
python scripts/pretrain_lm.py --tokenizer tokenizer.json --preset gpt-10m

# SFT and offline preference optimization (dpo, ipo, cpo, simpo, orpo, repo, kto)
python scripts/sft.py --tokenizer tokenizer.json --checkpoint checkpoints/lm/step_5000
python scripts/preference.py --algorithm dpo --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000

# Online RL (GSM8K) and sampling
python scripts/grpo.py --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000
python scripts/generate.py --tokenizer tokenizer.json --checkpoint checkpoints/grpo/step_500 --prompt "Solve 12 + 30."

# Inspect or import a curated Hugging Face model
python scripts/hf_inspect.py --model smollm2-135m
python scripts/import_hf.py --model smollm2-135m --save-dir checkpoints/imported/smollm2-135m --verify
```

`scripts/grpo.py` runs a shared rollout-verify-update loop across `ppo`, `grpo`, `drgrpo`, `grpo_lite`, `dapo`, `gspo`, `rloo`, multi-turn `agentic_turn` and `agentic_trajectory` (with `--agentic-advantage-estimator` and `--agentic-loss-normalizer` for controlled objective ablations), and research variants (`tpo`, `vpo`, `dg`, `aspo`, and related lanes). Collecting them behind one script lets you point two algorithms at the exact same checkpoint and verifier—for instance, comparing GRPO against Dr.GRPO, which replaces per-group standard-deviation scaling and response-length normalization with centered rewards over a fixed generation-budget denominator.

Alongside GSM8K and `reasoning_gym`, `scripts/grpo.py` ships with deterministic zero-download verifier tasks (`format_answer`, `mini_arithmetic`, `tool_call_json`, `tiny_code_repair`, and `verifier_hacking_code_repair`) plus the one- and two-tool calculator environments (`agentic_calculator`, `calculator_trajectory`):

```bash
python scripts/grpo.py \
  --algorithm tpo \
  --task format_answer \
  --tokenizer tokenizer.json \
  --checkpoint checkpoints/sft/step_500 \
  --rl-metrics-every 1 \
  --rl-trace-samples 8
```

Per-step RL telemetry goes to `online_rl_metrics.jsonl`. Passing `--rl-trace-samples` writes sampled rollouts to `trajectories.jsonl` so failure modes can be diagnosed directly from generated text.

## Modular GPT components and ablations

All architectural and optimization axes share one `GPT` model and strict `GPTConfig` validation:

- **Attention:** `mha`, `mqa`, `gqa`, QK-Norm, gated GQA, partial RoPE, KV-tied GQA, `sliding_window`, `block_sparse`, `learned_block_gqa` (with optional cross-layer sparse index sharing via `--sparse-index-share-interval`), `lighthouse_mha`, `iha`, compressed/latent attention (`csa`, `hca`, `mla`), and linear/recurrent attention (`cosformer`, `lightning`, `gated_deltanet`, `gated_deltanet2`), running on `sdpa`, `flash_ref`, or the Triton `flash` backend.
- **Position encodings:** `rope`, `yarn_rope`, `proportional_rope`, `alibi`, `t5_relative`, `kerple_log`, `kerple_power`, `learned`, `sinusoidal`, and `none` (NoPE).
- **Norms, FFNs, and MoE:** `rmsnorm`, `zero_centered_rmsnorm`, and `layernorm` (pre- or `--post-norm`); dense FFNs (`swiglu`, `gelu`, `gelu_tanh`, `geglu`, `reglu`, and Kimi K3's bounded `situ_glu`); and MoE routers (`moe`, `switch_moe`, `mixtral_moe`, `expert_choice_moe`, `deepseek_moe`, `qwen3_next_moe`, `aux_free_moe`, `quantile_moe`, `base_moe`, `gemma4_moe`).
- **Residual connections:** standard `residual`, Hyper-Connections (`hc`), Manifold Hyper-Connections (`mhc`), and Kimi K3 Attention Residuals (`attnres`).
- **Optimizers, schedules, and auxiliary objectives:** `adamw`, `lion`, `muon` (with optional `--muon-per-head`), `soft_muon`, and online `kl_shampoo`; `cosine`, `linear`, `constant`, and `wsd` schedules; plus gradient checkpointing, QK-Clip, sequential/parallel MTP, LayerSkip, future summary, Jacobi forcing, and token superposition.
- **Decoding modes (`scripts/generate.py`):** autoregressive (`ar`), `mtp_speculative`, `mtp_speculative_cached`, `mtp_tree`, `self_speculative`, `self_speculative_shared`, and `jacobi`.

Matched single-axis comparison scripts live under `scripts/compare_attention.py`, `scripts/compare_position.py`, `scripts/compare_connection.py`, and `scripts/compare_mtp.py`.

## Track 3: Controlled study on Qwen3-0.6B

[`research/README.md`](research/README.md) documents a staged empirical study using Minilab's native Qwen3-0.6B + LoRA + `structured_output` + `agentic_trajectory` stack on an exact two-tool calculator task.

The study isolates three prerequisites that are easily blurred together when an RL run appears to fail. First, the imported 0.6B policy already carried strong language and tool priors yet scored zero strict two-tool successes, giving group-relative RL zero gradient; format-only SFT produced sparse reward contrast, after which online training reward climbed while held-out reward fell (`-4.17 pp` across three seeds). Second, static demonstrations failed even on seen training prompts because they omitted the returned output of the first tool; switching to observation-conditioned trajectories raised strict two-tool success by `+70.83 pp` across three seeds, and biasing replay toward at-risk canonical skills kept prior behavior inside a `-5 pp` non-inferiority margin on an independent 576-record audit. Third, once both reachability and retention were met, a 20-step RL block beat matched learning-rate-zero controls in all five seeds by `+20.31 pp` on average (95% CI `[3.07, 37.56]`) with full retention. Under that 20-step budget, even the weaker step-25 predecessor learned (`+6.25 pp`), showing that the apparent competence threshold depended on the finite rollout budget. A closing 2x2 factorial across advantage standardization and token-loss normalization replicated positive learning in every arm and shortened completions by `5.30` tokens (95% CI `[-10.24, -0.37]`) at identical `pass@4`, cleanly separating response length from policy efficacy.

## Repository layout

- `minilab/models/`: `GPT`, `GPTConfig`, and shared transformer helpers (`gpt.py`, `transformer_utils.py`).
- `minilab/nn/`: attention variants (standard, sparse, compressed, latent, linear, Triton), position encodings, norms, FFNs, MoE routers, residual connections, optimizers, and LoRA.
- `minilab/tokenizers/`: byte, character, BPE, unigram, WordPiece, and Hugging Face tokenizer wrappers.
- `minilab/trainer.py`, `minilab/alignment.py`, `minilab/preference_alignment.py`, `minilab/online_rl.py`, `minilab/agentic_lanes.py`: pretraining, SFT, preference, and online RL trainers.
- `minilab/data.py`, `minilab/tasks/`, `minilab/verifiers.py`: corpus loaders (TinyStories, Alpaca, HH-RLHF, UltraFeedback, GSM8K), `agentic_calculator`, `structured_output`, `verifier_toys`, `reasoning_gym`, and rule-based/learned verifiers.
- `minilab/generation.py`, `minilab/evaluation.py`, `minilab/evalbench.py`, `minilab/diagnostics.py`, `minilab/rl_diagnostics.py`: decoding, evaluation, VRAM/FLOPs estimation, and RL telemetry.
- `minilab/presets.py`, `minilab/hf_presets.py`, `minilab/hf_cache.py`, `minilab/base.py`, `minilab/config.py`, `minilab/checks.py`, `minilab/losses.py`, `minilab/registry.py`: shared infrastructure and presets.
- `scripts/`: training, evaluation, generation, HF inspection/import, VRAM planning, generation benchmarking (`benchmark_generation.py`), and component comparisons (`compare_*.py`).
- `recipes/`: end-to-end workflows under [`recipes/local_training/`](recipes/local_training/README.md) and [`recipes/hf_to_native/`](recipes/hf_to_native/README.md).
- `research/`: full experimental report and figures in [`research/README.md`](research/README.md).

## Verification

```bash
python -m compileall -q minilab scripts
```

Checkpoints, run outputs, and local Hugging Face caches (`.cache/huggingface/`) are excluded from git.
