# 01 Pretrain tiny GPT

Pretraining fits the base language model by next-token prediction on TinyStories, giving stages 02 through 05 their starting policy. SFT, preference fine-tuning, and RLVR can only reshape and reweight capabilities the base model can express, so the preset and step count chosen here set the quality ceiling for the rest of the pipeline.

```bash
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

## Defaults and scaling

Defaults train `gpt-10m` (7.34M parameters with the 4k tokenizer) for 1,000 steps over 10,000 TinyStories rows (`SEQ_LEN=512`, `BATCH_SIZE=8`, `LR=3e-4`, `WARMUP_STEPS=50`, gradient checkpointing enabled), saving to `checkpoints/local_training/lm/step_1000`. Before constructing the model and optimizer, `run.sh` calls `scripts/estimate_vram.py` so obvious OOM settings are caught upfront. `DATASET` also accepts `wikitext`, `openwebtext`, and `text8` (pass `MAX_EXAMPLES=0` for `text8`). See `config.yaml` for all overrides.

A 1,000-step `gpt-10m` run finishes quickly and learns short-range TinyStories phrasing, though stories remain disconnected. Coherent multi-sentence stories generally appear around `gpt-25m` trained for 3,000 steps:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

The model architecture chosen here is saved in `config.json` and loaded automatically by stages 02 through 05. Downstream scripts refuse to load a checkpoint if dimensions disagree. If you override `MAX_STEPS`, `SAVE_DIR`, or `TOKENIZER`, pass the matching paths into stage 02.
