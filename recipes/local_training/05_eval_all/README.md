# 05 Eval all

Evaluates the four checkpoints produced across the local pipeline (`base`, `sft`, `preference`, and `grpo`) by running `scripts/evaluate.py` on each one in turn. Any missing checkpoint is skipped with a short notice so you can run this script after a partial pipeline (for example, right after SFT) to check progress so far.

```bash
bash recipes/local_training/05_eval_all/run.sh
```

Defaults are `DATASET=tinystories`, `SEQ_LEN=512`, `NUM_SAMPLES=10`, and the default final checkpoint paths from recipes `01` through `04` (`BASE_CHECKPOINT`, `SFT_CHECKPOINT`, `PREFERENCE_CHECKPOINT`, `GRPO_CHECKPOINT`). If you switched `ALGORITHM` in recipe `03` or changed `MAX_STEPS` in any stage, pass the matching paths:

```bash
PREFERENCE_CHECKPOINT=checkpoints/local_training/preference_simpo/step_300 \
NUM_SAMPLES=50 \
bash recipes/local_training/05_eval_all/run.sh
```
