# Local training recipes

These six recipes run a complete from-scratch GPT pipeline on a single GPU, from training a tokenizer to evaluating every stage side by side. Run them in order from the repository root:

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
bash recipes/local_training/02_sft_tiny_instruct/run.sh
bash recipes/local_training/03_preference_tiny/run.sh
bash recipes/local_training/04_grpo_tiny_math/run.sh
bash recipes/local_training/05_eval_all/run.sh
```

| Recipe | Stage | Default output |
| --- | --- | --- |
| `00_train_tokenizer` | Train 4k BPE tokenizer on TinyStories | `checkpoints/local_training/tokenizer.json` |
| `01_pretrain_tiny_gpt` | Pretrain `gpt-10m` base model on TinyStories | `checkpoints/local_training/lm/step_1000` |
| `02_sft_tiny_instruct` | Supervised fine-tuning on Alpaca | `checkpoints/local_training/sft/step_500` |
| `03_preference_tiny` | Offline preference tuning (DPO on HH-RLHF) | `checkpoints/local_training/preference_dpo/step_300` |
| `04_grpo_tiny_math` | Verifier-guided RLVR (GRPO on GSM8K) | `checkpoints/local_training/grpo/step_100` |
| `05_eval_all` | Perplexity, diversity, and samples for all stages | stdout |

Both recipe `03` and recipe `04` start from the SFT checkpoint (`checkpoints/local_training/sft/step_500`) by default. Pass `SFT_CHECKPOINT=...` to recipe `04` if you want GRPO to start from a preference-tuned checkpoint instead. Every recipe also accepts `TOKENIZER=...` (default `checkpoints/local_training/tokenizer.json`) if you save your tokenizer elsewhere.

## Scaling beyond the defaults

The defaults are sized to finish quickly and exercise every component end to end. Override environment variables when you want a stronger model or a different objective:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
NUM_GENERATIONS=8 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

If you change `MAX_STEPS`, `ALGORITHM`, or `SAVE_DIR` in an earlier step, pass the matching checkpoint path (`BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, or `GRPO_CHECKPOINT`) into downstream recipes. The model architecture chosen in recipe `01` is saved in `config.json` and loaded automatically by recipes `02` through `05`; setting `PRESET` in recipes `02` through `04` only updates the upfront VRAM estimate.

Recipes `01` through `04` run `scripts/estimate_vram.py` automatically before launching training, and you can also invoke it directly before scaling up:

```bash
python scripts/estimate_vram.py --model gpt-25m --method grpo --seq-len 512 --batch-size 1 --num-generations 4
```

Each recipe directory holds its runner (`run.sh`), a reference config (`config.yaml`), usage notes (`README.md`), what to check in the logs and files (`expected_metrics.md`), and representative terminal output (`sample_outputs.md`).
