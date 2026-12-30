# Minilab

Minilab is a single-GPU PyTorch codebase for pretraining, fine-tuning, and running reinforcement learning on small GPT models. Every stage uses one `GPT` implementation whose internals (attention, positional encoding, normalization, FFN or MoE blocks, residual connections, LoRA adapters, and optimizers) swap in by name through CLI flags and registries.

You can run the full pipeline from scratch on tiny models or import pretrained Hugging Face checkpoints (SmolLM2 and dense Qwen3) into the same native checkpoint format so both tracks share identical SFT, preference, and RLVR trainers. The repo also includes a controlled post-training study on Qwen3-0.6B in [`research/README.md`](research/README.md).

## Install

Minilab requires Python 3.10+ and installs PyTorch, NumPy, `regex`, `tqdm`, and `pyyaml` by default:

```bash
python -m pip install -e ".[data,dev]"
```

Optional extras cover the rest:

- `data`: Hugging Face `datasets` for TinyStories, Alpaca, HH-RLHF, UltraFeedback, and GSM8K.
- `hf`: `transformers` (>= 4.51), `huggingface_hub`, and `safetensors` for inspecting, sampling from, and importing HF models.
- `flash` (or `triton`): `triton` for the in-repo CUDA flash attention backend.
- `logging`: `aim` for experiment tracking.
- `reasoning`: `reasoning-gym` for procedural reasoning tasks.
- `dev`: `pytest` and `ruff`.

## Local end-to-end pipeline

The six scripts under [`recipes/local_training/`](recipes/local_training/README.md) run a complete from-scratch pass from tokenizer training through evaluation. Run them from the repository root:

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

Default step counts and batch sizes are small so each stage finishes in a few minutes on an 8 GB GPU. Override `PRESET`, `MAX_STEPS`, `MAX_EXAMPLES`, `BATCH_SIZE`, or `SEQ_LEN` when scaling up.

| Preset | Dim | Layers | Heads | Context | Params (4k vocab) | Typical use |
|---|---:|---:|---:|---:|---:|---|
| `gpt-10m` | 256 | 6 | 8 | 512 | 7.3M | quick local iteration across all stages |
| `gpt-25m` | 384 | 8 | 8 | 512 | 20.5M | stronger laptop pretraining and alignment runs |
| `gpt-60m` | 512 | 12 | 8 | 1024 | 52.4M | larger runs with extra VRAM headroom |

Parameter counts shift noticeably with vocabulary size. Input embeddings and `lm_head` share weights, yet at `gpt-10m` width (`dim=256`) a 4,096-token vocabulary gives 7.34M total parameters while a 16,384-token vocabulary raises that to 10.49M (roughly +3.1M to +6.3M across the three presets).

At the default tiny budgets, watch loss trends and stage-to-stage shifts rather than absolute task scores. Coherent TinyStories narration generally starts showing up around `gpt-25m` after ~3,000 steps. During SFT and preference tuning, response formatting adapts long before factual accuracy improves. During GRPO, any prompt where every rollout scores zero produces zero group-relative advantage and zero gradient, so a stalled RL run usually needs more SFT steps upstream before touching RL hyperparameters.

To check memory before a longer run, use `scripts/estimate_vram.py`:

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

Every training run also writes `run_metrics.json` into both its final checkpoint directory and save root, recording wall time, throughput, and PyTorch peak CUDA memory (`max_memory_allocated_gb` and `max_memory_reserved_gb`).

## Imported Hugging Face models and LoRA

[`recipes/hf_to_native/`](recipes/hf_to_native/README.md) converts curated SmolLM2 and dense Qwen3 checkpoints into Minilab's native format, verifies logits against the source model, and runs the same SFT, preference, and RLVR scripts on them.

Import a checkpoint and run native Q/V LoRA fine-tuning:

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

To teach exact raw-code, tool-call, and final-answer envelopes before online RL, use `--dataset structured_output`:

```bash
python scripts/sft.py \
  --dataset structured_output \
  --tokenizer checkpoints/imported/qwen3-0.6b/tokenizer.json \
  --checkpoint checkpoints/imported/qwen3-0.6b \
  --save-dir checkpoints/imported/qwen3-0.6b-structured-sft \
  --lora-rank 4 \
  --lora-alpha 8 \
  --max-steps 50
```

You can also run the deterministic two-turn calculator check directly through `scripts/grpo.py`:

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

## Direct CLI usage

All recipes wrap standalone entry points in `scripts/`. Every trainer supports `--resume-from` and validates tokenizer hashes and resume-critical config fields before loading state.

```bash
# Tokenizer and pretraining
python scripts/train_tokenizer.py --dataset tinystories --save tokenizer.json
python scripts/pretrain_lm.py --tokenizer tokenizer.json --preset gpt-10m

# SFT and preference optimization (dpo, ipo, cpo, orpo, repo, simpo, kto)
python scripts/sft.py --tokenizer tokenizer.json --checkpoint checkpoints/lm/step_5000
python scripts/preference.py --algorithm dpo --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000

# Online RL (GSM8K) and sampling
python scripts/grpo.py --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000
python scripts/generate.py --tokenizer tokenizer.json --checkpoint checkpoints/grpo/step_500 --prompt "Solve 12 + 30."

# Inspect or import a curated HF preset
python scripts/hf_inspect.py --model smollm2-135m
python scripts/import_hf.py --model smollm2-135m --save-dir checkpoints/imported/smollm2-135m --verify
```

`scripts/grpo.py` shares one rollout-score-update loop across `grpo`, `drgrpo`, `dapo`, `gspo`, `rloo`, `ppo`, `tpo`, and `vpo`. For example, `drgrpo` drops GRPO's per-group standard-deviation scaling and per-response length normalization, using centered rewards and a fixed generation-budget denominator instead.

Alongside GSM8K, `scripts/grpo.py` supports four synthetic deterministic-verifier tasks (`format_answer`, `mini_arithmetic`, `tool_call_json`, and `tiny_code_repair`) that need no external dataset download:

```bash
python scripts/grpo.py \
  --algorithm tpo \
  --task format_answer \
  --tokenizer tokenizer.json \
  --checkpoint checkpoints/sft/step_500 \
  --rl-metrics-every 1 \
  --rl-trace-samples 8
```

Per-step RL telemetry goes to `online_rl_metrics.jsonl`. Passing `--rl-trace-samples` also writes sampled rollouts to `trajectories.jsonl` so you can inspect completions directly when debugging a run.

## Swappable GPT components

Because model internals are selected through registries, controlled ablations stay on one codebase:

- **Attention:** MHA, MQA, GQA, QK-Norm, sliding window, block-sparse, learned block-sparse GQA (with optional shared sparse indexing), compressed/latent variants (CSA, HCA, MLA), and linear/recurrent variants, plus a Triton flash backend.
- **Positions:** learned, sinusoidal, RoPE, YaRN, proportional local-global RoPE, ALiBi, T5 relative bias, KERPLE, and NoPE.
- **Norms, FFNs, and connections:** RMSNorm, LayerNorm, dense gated FFNs, MoE routers, standard residuals, Hyper-Connections, and Manifold Hyper-Connections.
- **Optimizers and objectives:** AdamW, Lion, Muon, soft-Muon, gradient checkpointing, QK-Clip, MTP, LayerSkip, future summary, Jacobi forcing, and token superposition.

Matched comparison scripts live under `scripts/compare_attention.py`, `scripts/compare_position.py`, `scripts/compare_connection.py`, and `scripts/compare_mtp.py`.

## Research study: two-tool RLVR on Qwen3-0.6B

[`research/README.md`](research/README.md) documents a controlled post-training study testing when verifier-guided RL improves a Qwen3-0.6B model on an exact two-tool calculator task.

The imported model had strong language and tool priors but zero strict two-tool successes, leaving group-relative RL with zero gradient. Format-only SFT exposed reward variation, yet online training reward then moved in the opposite direction of held-out reward. Switching to observation-conditioned trajectory SFT—showing the second tool call conditioned on the returned output of the first—lifted held-out two-tool accuracy by 70.83 percentage points across three seeds, and a canonical-biased replay mixture kept prior code, single-tool, and formatting behavior within the 5-point non-inferiority margin on an independent 576-record audit.

With both reachability and retention satisfied, a 20-step RL run on five fresh seeds beat matched learning-rate-zero controls in every seed by 20.31 percentage points on average (95% CI [3.07, 37.56]) with zero retention regressions. Under that 20-step budget even the weaker step-25 checkpoint learned (+6.25 pp), showing the earlier competence cutoff depended on the finite rollout budget. A 2x2 factorial across advantage standardization and token-loss normalization reproduced positive learning in all four arms and shortened completions by 5.30 tokens (95% CI [-10.24, -0.37]) without separating reward.

## Repository layout

- `minilab/models/`: `GPT`, `GPTConfig`, and shared transformer helpers (`gpt.py`, `transformer_utils.py`).
- `minilab/nn/`: attention modules (standard, sparse, compressed, latent, linear, Triton), position encodings, norms, FFNs, MoE, residual connections, optimizers, and LoRA.
- `minilab/tokenizers/`: byte, character, BPE, unigram, WordPiece, and Hugging Face tokenizer wrappers.
- `minilab/trainer.py`, `minilab/alignment.py`, `minilab/preference_alignment.py`, `minilab/online_rl.py`, `minilab/agentic_lanes.py`: pretraining, SFT, preference, and online RL trainers.
- `minilab/data.py`, `minilab/tasks/`, `minilab/verifiers.py`: dataset loaders (TinyStories, Alpaca, HH-RLHF, UltraFeedback, GSM8K), `agentic_calculator`, `structured_output`, `verifier_toys`, `reasoning_gym`, and verifiers.
- `minilab/generation.py`, `minilab/evaluation.py`, `minilab/evalbench.py`, `minilab/diagnostics.py`, `minilab/rl_diagnostics.py`: decoding, perplexity/diversity evaluation, VRAM/FLOPs estimation, and RL telemetry.
- `minilab/presets.py`, `minilab/hf_presets.py`, `minilab/hf_cache.py`, `minilab/base.py`, `minilab/config.py`, `minilab/checks.py`, `minilab/losses.py`, `minilab/registry.py`: shared infrastructure and presets.
- `scripts/`: training, evaluation, generation, HF inspection/import, VRAM estimation, generation benchmarking (`benchmark_generation.py`), and component comparisons (`compare_*.py`).
- `recipes/`: runnable end-to-end tracks under [`recipes/local_training/`](recipes/local_training/README.md) and [`recipes/hf_to_native/`](recipes/hf_to_native/README.md).
- `research/`: full experimental record and figures in [`research/README.md`](research/README.md).

## Verification

```bash
python -m compileall -q minilab scripts
```

Checkpoints, run outputs, and local Hugging Face caches (`.cache/huggingface/`) are excluded from git.
