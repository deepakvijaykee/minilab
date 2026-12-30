# 05 Eval all

Runs `scripts/evaluate.py` across the four checkpoints produced by stages 01 through 04 (`base`, `sft`, `preference`, and `grpo`). Any missing checkpoint is skipped with a notice, so you can run this after a partial pipeline without errors.

```bash
bash recipes/local_training/05_eval_all/run.sh
```

Each evaluated checkpoint prints validation perplexity on TinyStories, generation diversity metrics (`Distinct-1`, `Distinct-2`, `Distinct-3`, and `Self-BLEU-4` over `NUM_SAMPLES`, default 10), and five sample continuations.

If you changed `MAX_STEPS`, `ALGORITHM`, or `SAVE_DIR` earlier, pass `BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, or `GRPO_CHECKPOINT` (plus `DATASET` or `NUM_SAMPLES` if desired; see `config.yaml`). With `NUM_SAMPLES=10`, small differences of a few hundredths are sampling noise; raise `NUM_SAMPLES=50` when comparing runs closely.
