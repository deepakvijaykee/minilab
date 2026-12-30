# Local training recipes

These six scripts run a complete GPT pretraining and post-training pipeline on a single GPU, starting from a fresh tokenizer and ending with a side-by-side evaluation across all stages. Default budgets are small so the whole pipeline finishes in minutes, letting you watch how each training stage changes the model before scaling up to larger presets.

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

Stage 00 trains the shared tokenizer whose hash is checked by every later checkpoint. Stage 01 pretrains the base GPT language model on TinyStories via next-token prediction. Stage 02 runs Supervised Fine-Tuning (SFT) on Alpaca prompt-response pairs $(x, y)$, masking prompt tokens so the model learns an instruction-following format. From that SFT checkpoint, stages 03 and 04 branch into two post-training methods—Direct Alignment Algorithms (such as DPO and SimPO) on preference pairs $(x, y_w, y_l)$ versus online Reinforcement Learning with Verifiable Rewards (RLVR) with GRPO—and stage 05 evaluates all four checkpoints together across `base -> sft -> preference -> grpo`.

| Stage | Role in the pipeline | Default output |
|---|---|---|
| `00_train_tokenizer` | Train 4k byte-level BPE tokenizer on TinyStories | `checkpoints/local_training/tokenizer.json` |
| `01_pretrain_tiny_gpt` | Pretrain `gpt-10m` base model on TinyStories | `checkpoints/local_training/lm/step_1000` |
| `02_sft_tiny_instruct` | Instruction fine-tuning (SFT) on Alpaca | `checkpoints/local_training/sft/step_500` |
| `03_preference_tiny` | Preference fine-tuning (DPO on HH-RLHF) | `checkpoints/local_training/preference_dpo/step_300` |
| `04_grpo_tiny_math` | Online RLVR (GRPO on GSM8K) | `checkpoints/local_training/grpo/step_100` |
| `05_eval_all` | Validation perplexity, diversity, and samples across stages | stdout |

## Scaling and chaining overrides

Scale any stage or swap algorithms through inline environment overrides:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
NUM_GENERATIONS=8 MAX_NEW_TOKENS=128 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

If you change `MAX_STEPS`, `ALGORITHM`, or `SAVE_DIR` in an earlier stage, pass the resulting step directory (`BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, or `GRPO_CHECKPOINT`) to downstream scripts. The model architecture chosen in stage 01 is saved in `config.json` and loaded automatically by stages 02 through 05; passing `PRESET` to stages 02–04 only updates the upfront VRAM estimate.

## Memory estimates and run metrics

Stages 01 through 04 run `scripts/estimate_vram.py` before initializing the model and optimizer, and you can call it directly before sizing a longer run:

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

Every training stage writes `run_metrics.json` into both its final `step_<N>` folder and its save root, capturing wall time, throughput, and—on CUDA—PyTorch's peak memory stats (`max_memory_allocated_gb`, `max_memory_reserved_gb`; omitted on CPU). Each stage folder holds `run.sh`, `config.yaml`, `README.md`, `expected_metrics.md`, and `sample_outputs.md`.
