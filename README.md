# Minilab

Minilab is a PyTorch lab for pretraining, post-training, and testing small GPT language models on a single laptop or workstation GPU. Instead of maintaining separate codebases per architecture, everything runs on one `GPT` model whose internals (attention, positional encoding, normalization, FFN or MoE blocks, residual connections, optimizers, and auxiliary objectives) swap in through flags and config fields.

Alongside from-scratch runs, the repo includes a small Hugging Face import path. Compatible checkpoints (currently SmolLM2) convert into Minilab's native format so you can run the exact same SFT, preference, and RLVR trainers on real pretrained weights.

## Install

```bash
python -m pip install -e ".[data,dev]"
```

The base package only requires PyTorch, NumPy, `regex`, `tqdm`, and `pyyaml`. Optional extras cover everything else:

- `data`: Hugging Face `datasets` for corpus and benchmark loaders.
- `hf`: `transformers`, `huggingface_hub`, and `safetensors` for inspecting, generating from, and importing HF models.
- `flash` (or `triton`): `triton` for the in-repo CUDA flash attention kernel.
- `logging`: `aim` for experiment tracking.
- `dev`: `pytest` and `ruff`.

## Local end-to-end workflow

The six scripts under `recipes/local_training/` walk through the full stack on a single GPU, from training a tokenizer to evaluating every stage. Run them from the repository root:

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

The default budgets are small so the whole pipeline finishes quickly on an 8 GB GPU. Override environment variables like `PRESET`, `MAX_STEPS`, `BATCH_SIZE`, or `SEQ_LEN` for longer runs (see [`recipes/local_training/README.md`](recipes/local_training/README.md)).

### Presets

Parameter counts below assume the default GPT setup (SwiGLU, RMSNorm, RoPE, weight-tied embeddings) with the default 4,096-token vocabulary. Moving to a 16,384-token vocabulary adds roughly 3M to 6M embedding parameters depending on model width.

| Preset | Dim | Layers | Heads | Seq len | Params (4k vocab) | Typical use |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-10m` | 256 | 6 | 8 | 512 | 7.3M | fast local iteration |
| `gpt-25m` | 384 | 8 | 8 | 512 | 20.5M | stronger laptop runs |
| `gpt-60m` | 512 | 12 | 8 | 1024 | 52.4M | larger runs with extra VRAM |

## Direct CLI usage

All recipes wrap the standalone CLIs in `scripts/`, which you can also call directly. Training scripts support exact continuation via `--resume-from` and validate tokenizer hashes and resume-critical config fields before loading state.

```bash
# Train a BPE tokenizer and pretrain a small GPT
python scripts/train_tokenizer.py --dataset tinystories --save tokenizer.json
python scripts/pretrain_lm.py --tokenizer tokenizer.json --preset gpt-10m

# Supervised fine-tuning and preference optimization
python scripts/sft.py --tokenizer tokenizer.json --checkpoint checkpoints/lm/step_5000
python scripts/preference.py --algorithm dpo --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000

# Verifier-guided RL (GSM8K) and text generation
python scripts/grpo.py --tokenizer tokenizer.json --checkpoint checkpoints/sft/step_3000
python scripts/generate.py --tokenizer tokenizer.json --checkpoint checkpoints/grpo/step_500 --prompt "Solve 12 + 30."
```

To inspect or import a curated Hugging Face checkpoint instead:

```bash
python scripts/hf_inspect.py --model smollm2-135m
python scripts/import_hf.py --model smollm2-135m --save-dir checkpoints/imported/smollm2-135m --verify
```

See [`recipes/hf_to_native/README.md`](recipes/hf_to_native/README.md) for the full import, SFT, preference, and GRPO track. For GPU attention kernel benchmarks and preflight checks, see [`recipes/experiments/msa_l4_attention/README.md`](recipes/experiments/msa_l4_attention/README.md) and [`recipes/experiments/validate_l4_attention/README.md`](recipes/experiments/validate_l4_attention/README.md).

## What you can vary

Minilab exposes most architectural and post-training choices on the same `GPT` backbone so you can isolate one axis at a time:

- **Tokenizers**: byte, character, BPE, unigram, WordPiece, and an HF tokenizer wrapper.
- **Attention**: MHA, MQA, GQA, QK-Norm, sliding window, block-sparse, learned block-sparse GQA (MSA-style), Lighthouse, IHA, MLA, compressed (CSA/HCA), and linear/recurrent variants (cosFormer, Lightning Attention 2, Gated DeltaNet), running on `sdpa`, `flash_ref`, or the Triton `flash` backend.
- **Positions**: RoPE, YaRN, proportional local-global RoPE, ALiBi, T5 relative bias, KERPLE, learned, sinusoidal, and NoPE.
- **Norms, FFNs, and connections**: RMSNorm, zero-centered RMSNorm, and LayerNorm; dense GLU/GELU and MoE FFNs; standard residual, Hyper-Connections (`hc`), and Manifold Hyper-Connections (`mhc`).
- **Pretraining objectives and optimizers**: AdamW, Lion, Muon, and soft-Muon, plus gradient checkpointing, QK-Clip, sequential/parallel MTP, LayerSkip, future summary, Jacobi forcing, and token superposition.
- **SFT and preference tuning**: response-masked SFT plus DPO, IPO, CPO, ORPO, RePO, SimPO, and KTO.
- **Online RL / RLVR**: PPO, GRPO, Dr.GRPO, GRPO-lite, GSPO, RLOO, DAPO, TPO, VPO, and sequence-level research variants, paired with rule-based and learned verifiers.

## Comparisons, evaluation, and diagnostics

Beyond the core training scripts, `scripts/` includes focused tools for benchmarking and controlled ablations:

- `scripts/compare_attention.py`, `scripts/compare_position.py`, `scripts/compare_connection.py`, `scripts/compare_mtp.py`: matched GPT experiments along one architectural or objective axis.
- `scripts/evaluate.py` and `scripts/evaluate_text8.py`: validation perplexity, `Distinct-N` and `Self-BLEU-4` generation diversity, and character-level `text8` bits/char.
- `scripts/benchmark_generation.py` and `scripts/benchmark_msa_attention.py`: decoding throughput across AR, KV-cached, speculative MTP, self-speculative, and Jacobi modes, plus CUDA dense vs. Triton flash vs. learned block-sparse GQA kernel timing.
- `scripts/estimate_vram.py`: upfront VRAM planning across presets, sequence lengths, optimizers, and post-training methods.

## Project layout

- `minilab/models/gpt.py`: `GPT` model and strict `GPTConfig` validation (with model presets in `minilab/presets.py` and `minilab/hf_presets.py`).
- `minilab/nn/`: attention modules, Triton flash kernel, positional encodings, norms, FFNs, MoE routers, residual connections, and optimizers.
- `minilab/tokenizers/`: byte, character, BPE, unigram, WordPiece, and Hugging Face tokenizer wrappers.
- `minilab/trainer.py`: training loop, checkpointing, resume validation, and `run_metrics.json` output.
- `minilab/preference_alignment.py`, `minilab/online_rl.py`, and `minilab/agentic_lanes.py`: SFT, preference trainers, online RLVR trainers, and pedagogy/tree-rollout helpers.
- `minilab/verifiers.py` and `minilab/tasks/`: rule-based and learned verifiers, GSM8K, and synthetic verifier tasks (`format_answer`, `mini_arithmetic`, `tool_call_json`, `tiny_code_repair`).
- `minilab/data.py`: pretraining, SFT, preference, KTO, prompted RL, and text-curation dataset utilities.
- `minilab/evaluation.py`, `minilab/evalbench.py`, `minilab/diagnostics.py`, and `minilab/rl_diagnostics.py`: perplexity, diversity, RULER/LongBench helpers, memory/FLOPs estimators, and online RL JSONL telemetry.
- `minilab/generation.py`: autoregressive, KV-cached, speculative MTP, self-speculative, and Jacobi decoding.
- `scripts/`: runnable CLIs for training, evaluation, generation, VRAM planning, HF import, benchmarking, and comparisons.
- `recipes/`: runnable workflows under `local_training/`, `hf_to_native/`, and `experiments/`.
- `tests/`: unit, attention backend, tokenizer, and smoke tests.

## Verification

```bash
python -m pytest -q
python -m ruff check minilab scripts tests
python -m compileall -q minilab scripts
```

Checkpoints, run outputs, and local Hugging Face caches (`.cache/huggingface/`) are excluded from git.
