# 02 SFT tiny instruct

Supervised Fine-Tuning (SFT)—also called instruction fine-tuning—turns the raw next-token base model from stage 01 into a model that responds to prompts. Using `scripts/sft.py`, this stage trains on Alpaca prompt-response pairs $(x, y)$ so stages 03 (preference fine-tuning) and 04 (online RLVR) start from an instruction-following policy instead of a TinyStories narrator.

```bash
bash recipes/local_training/02_sft_tiny_instruct/run.sh
```

## How SFT behaves at small scale

`SFTDataset` masks prompt tokens $x$ with `-100` so cross-entropy loss is computed only on the response tokens $y$, while updating all model weights. On a 7.3M TinyStories base, prompt-response formatting (answering a question cleanly and stopping) adapts within a few hundred steps, whereas factual accuracy stays weak because the tiny base model was never pretrained on world facts. Even so, learning that basic format is a necessary prerequisite before preference fine-tuning or RLVR.

Defaults load `BASE_CHECKPOINT=checkpoints/local_training/lm/step_1000` and train for 500 steps on 2,000 Alpaca examples (`BATCH_SIZE=4`, `SEQ_LEN=512`, `LR=1e-4`, `WARMUP_STEPS=50`), saving to `checkpoints/local_training/sft/step_500`. See `config.yaml` for all overrides.

If you changed `PRESET` or `MAX_STEPS` in stage 01, pass the matching checkpoint (and `PRESET` so `estimate_vram.py` reflects the larger model):

```bash
PRESET=gpt-25m BASE_CHECKPOINT=checkpoints/local_training/lm/step_3000 bash recipes/local_training/02_sft_tiny_instruct/run.sh
```
