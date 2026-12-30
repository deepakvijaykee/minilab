# 05 Eval all

Stage 05 closes the local pipeline by evaluating all four checkpoints (`base`, `sft`, `preference`, and `grpo`) through one call to `scripts/evaluate.py` each. Missing checkpoints are skipped with a clear notice, making it easy to inspect a partial run at any point.

```bash
bash recipes/local_training/05_eval_all/run.sh
```

Each stage prints validation perplexity on TinyStories, generation diversity (`Distinct-1`, `Distinct-2`, `Distinct-3`, and `Self-BLEU-4` over `NUM_SAMPLES`, default 10), and five sample continuations. Reading those numbers across the four checkpoints reveals how each post-training objective shifts the base distribution—where domain drift moves perplexity upward, how sharply SFT and preference tuning narrow output diversity, and whether a checkpoint has collapsed into repetition.

If you overrode `MAX_STEPS`, `ALGORITHM`, or `SAVE_DIR` earlier, pass `BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, or `GRPO_CHECKPOINT` (as well as `DATASET` or `NUM_SAMPLES`; see `config.yaml`). At `NUM_SAMPLES=10`, differences of a few hundredths are sampling variance; raise `NUM_SAMPLES=50` when comparing checkpoints closely.
