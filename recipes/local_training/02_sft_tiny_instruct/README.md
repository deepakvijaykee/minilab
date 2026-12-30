# 02 SFT tiny instruct

Runs supervised fine-tuning on Alpaca starting from the pretrained checkpoint from recipe `01`.

```bash
bash recipes/local_training/02_sft_tiny_instruct/run.sh
```

`SFTDataset` masks prompt tokens with `-100` so cross-entropy applies only to response tokens while updating all model weights. On a 7.3M TinyStories base, this teaches the model to answer prompts in short instruction-following style instead of continuing like a bedtime story, giving recipes `03` and `04` a usable starting policy.

By default, this loads `checkpoints/local_training/lm/step_1000` and trains for 500 steps on 2,000 Alpaca examples (`BATCH_SIZE=4`, `SEQ_LEN=512`, `LR=1e-4`, `WARMUP_STEPS=50`), saving to `checkpoints/local_training/sft/step_<MAX_STEPS>` (see `config.yaml` for all overrides). If you changed `PRESET` or `MAX_STEPS` in recipe `01`, pass `BASE_CHECKPOINT` (and `PRESET` so the upfront VRAM estimate matches):

```bash
PRESET=gpt-25m BASE_CHECKPOINT=checkpoints/local_training/lm/step_3000 bash recipes/local_training/02_sft_tiny_instruct/run.sh
```
