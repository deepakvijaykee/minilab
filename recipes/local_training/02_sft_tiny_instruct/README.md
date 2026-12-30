# 02 SFT tiny instruct

Fine-tunes the pretrained checkpoint from stage 01 on Alpaca using `scripts/sft.py`. `SFTDataset` masks prompt tokens with `-100` so cross-entropy applies only to response tokens while updating all model weights.

```bash
bash recipes/local_training/02_sft_tiny_instruct/run.sh
```

## Defaults and overrides

Defaults load `BASE_CHECKPOINT=checkpoints/local_training/lm/step_1000` and train for 500 steps on 2,000 Alpaca examples (`BATCH_SIZE=4`, `SEQ_LEN=512`, `LR=1e-4`, `WARMUP_STEPS=50`), writing to `checkpoints/local_training/sft/step_500`. See `config.yaml` for all overrides.

If you changed `PRESET` or `MAX_STEPS` in stage 01, pass the matching checkpoint (and `PRESET` so the upfront VRAM estimate reflects the larger model):

```bash
PRESET=gpt-25m BASE_CHECKPOINT=checkpoints/local_training/lm/step_3000 bash recipes/local_training/02_sft_tiny_instruct/run.sh
```
