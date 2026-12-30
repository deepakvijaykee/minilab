# Local training recipes

These six scripts walk through a full GPT training pipeline on a single GPU, starting from an untrained tokenizer and ending with a side-by-side evaluation across all stages. Default budgets are small so the whole pipeline finishes in minutes; scale up with environment overrides once everything runs cleanly.

Install the `data` extra and run each stage from the repository root:

```bash
python -m pip install -e ".[data]"

bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

Pretraining feeds SFT; preference optimization and GRPO both branch from the SFT checkpoint by default, and stage 05 evaluates all four checkpoints together:

| Stage | Purpose | Default output |
|---|---|---|
| `00_train_tokenizer` | 4k byte-level BPE tokenizer on TinyStories | `checkpoints/local_training/tokenizer.json` |
| `01_pretrain_tiny_gpt` | `gpt-10m` base model on TinyStories | `checkpoints/local_training/lm/step_1000` |
| `02_sft_tiny_instruct` | Instruction SFT on Alpaca | `checkpoints/local_training/sft/step_500` |
| `03_preference_tiny` | Offline preference tuning (DPO on HH-RLHF) | `checkpoints/local_training/preference_dpo/step_300` |
| `04_grpo_tiny_math` | Verifier-guided RLVR (GRPO on GSM8K) | `checkpoints/local_training/grpo/step_100` |
| `05_eval_all` | Validation perplexity, diversity, and samples | stdout |

## Scaling and chaining overrides

Override variables inline to scale a stage or swap algorithms:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
NUM_GENERATIONS=8 MAX_NEW_TOKENS=128 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

If you change `MAX_STEPS`, `ALGORITHM`, or `SAVE_DIR` in an earlier stage, pass the resulting path (`BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, or `GRPO_CHECKPOINT`) to downstream stages. The model architecture chosen in stage 01 is saved in `config.json` and loaded automatically downstream, so setting `PRESET` in stages 02 through 04 only updates the upfront VRAM estimate.

## Memory and run metrics

Stages 01 through 04 call `scripts/estimate_vram.py` before training starts. You can also run it directly before planning a larger job:

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

Every training stage writes `run_metrics.json` into both its final `step_<N>` directory and its save root. On CUDA, that file records `max_memory_allocated_gb` and `max_memory_reserved_gb` from PyTorch's peak memory counters (omitted on CPU). Each stage folder contains `run.sh`, `config.yaml`, `README.md`, `expected_metrics.md`, and `sample_outputs.md`.
