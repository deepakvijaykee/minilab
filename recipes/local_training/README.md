# Local training recipes

These six stages run an entire GPT training lifecycle on a single GPU, starting from raw text and ending with a side-by-side audit of every checkpoint. Default budgets are deliberately small so the full chain finishes in minutes—fast enough to watch how each training objective reshapes the model's output distribution before spending hours on larger presets.

Install the `data` extra and run the stages in order from the repository root:

```bash
python -m pip install -e ".[data]"

bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

## How the six stages connect

Each stage hands off a concrete capability—and a constraint—to the next. Stage 00 fixes the vocabulary and token-to-ID contract verified by hash in every later checkpoint. Stage 01 fits a next-token density over TinyStories, establishing the base distribution that every alignment stage can only reweight. Stage 02 masks prompt tokens so cross-entropy teaches an instruction-response template on top of that base. From that shared SFT checkpoint, stages 03 and 04 branch into two different alignment mechanisms—offline chosen-vs-rejected preference margins versus online rollout-and-verify RL—and stage 05 evaluates all four checkpoints together so you can read the full distributional shift across `base -> sft -> preference -> grpo`.

| Stage | Role in the pipeline | Default output |
|---|---|---|
| `00_train_tokenizer` | Build 4k byte-level BPE vocabulary on TinyStories | `checkpoints/local_training/tokenizer.json` |
| `01_pretrain_tiny_gpt` | Pretrain `gpt-10m` base model on TinyStories | `checkpoints/local_training/lm/step_1000` |
| `02_sft_tiny_instruct` | Response-masked instruction SFT on Alpaca | `checkpoints/local_training/sft/step_500` |
| `03_preference_tiny` | Offline preference tuning (DPO on HH-RLHF) | `checkpoints/local_training/preference_dpo/step_300` |
| `04_grpo_tiny_math` | Online verifier-guided RL (GRPO on GSM8K) | `checkpoints/local_training/grpo/step_100` |
| `05_eval_all` | Validation perplexity, diversity, and samples across stages | stdout |

## Scaling and chaining overrides

Once the default pass completes cleanly, scale up through inline environment overrides:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
NUM_GENERATIONS=8 MAX_NEW_TOKENS=128 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

If you change `MAX_STEPS`, `ALGORITHM`, or `SAVE_DIR` in an earlier stage, pass the resulting step directory (`BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, or `GRPO_CHECKPOINT`) to downstream scripts. The architecture chosen in stage 01 is saved in `config.json` and loaded automatically by stages 02 through 05; passing `PRESET` to stages 02–04 only updates the upfront VRAM estimate.

## Memory estimates and run metrics

Stages 01 through 04 run `scripts/estimate_vram.py` before initializing the model and optimizer, and you can invoke it directly when sizing larger experiments:

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

Every training stage writes `run_metrics.json` into both its final `step_<N>` folder and its save root, capturing wall time, throughput, and—on CUDA—PyTorch's peak allocated and reserved memory (`max_memory_allocated_gb`, `max_memory_reserved_gb`; omitted on CPU). Each stage folder holds its `run.sh`, `config.yaml`, usage notes (`README.md`), diagnostic guide (`expected_metrics.md`), and representative terminal output (`sample_outputs.md`).
