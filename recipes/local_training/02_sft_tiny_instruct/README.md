# 02 SFT tiny instruct

Supervised fine-tuning bridges raw next-token continuation and downstream alignment. Using `scripts/sft.py`, this stage adapts the pretrained checkpoint from stage 01 on Alpaca instruction-response pairs so stages 03 (preference optimization) and 04 (online RLVR) start from a policy that answers prompts instead of continuing bedtime stories.

```bash
bash recipes/local_training/02_sft_tiny_instruct/run.sh
```

## How response-masked SFT behaves at small scale

`SFTDataset` sets prompt target tokens to `-100`, focusing cross-entropy strictly on assistant response tokens while updating all weights. On a 7.3M TinyStories base, this cleanly separates two learning rates inside the model: response scaffolding (Q&A framing, opening style, concise endings) lives in a relatively low-dimensional token-frequency shift and adapts within a few hundred steps, whereas factual world knowledge requires pretraining scale and data the tiny base never saw. Establishing that response template is still essential—both preference margins and verifier-guided rollouts rely on the policy emitting answer-shaped continuations.

Defaults load `BASE_CHECKPOINT=checkpoints/local_training/lm/step_1000` and train for 500 steps on 2,000 Alpaca examples (`BATCH_SIZE=4`, `SEQ_LEN=512`, `LR=1e-4`, `WARMUP_STEPS=50`), saving to `checkpoints/local_training/sft/step_500`. See `config.yaml` for all overrides.

If you scaled up `PRESET` or `MAX_STEPS` in stage 01, pass the matching checkpoint (and `PRESET` so `estimate_vram.py` sizes the larger model accurately):

```bash
PRESET=gpt-25m BASE_CHECKPOINT=checkpoints/local_training/lm/step_3000 bash recipes/local_training/02_sft_tiny_instruct/run.sh
```
