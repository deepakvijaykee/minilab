# 01 Pretrain tiny GPT

Pretraining builds the base probability distribution that every later stage works from. SFT, preference tuning, and RLVR can reweight and sharpen behaviors already supported by this checkpoint, so the capacity and step budget chosen here set the ceiling for stages 02 through 05.

```bash
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

## Defaults and scaling

Defaults train `gpt-10m` (7.34M parameters with the 4k tokenizer) for 1,000 steps over 10,000 TinyStories rows (`SEQ_LEN=512`, `BATCH_SIZE=8`, `LR=3e-4`, `WARMUP_STEPS=50`, gradient checkpointing enabled), writing to `checkpoints/local_training/lm/step_1000`. Before constructing the model and optimizer, `run.sh` prints a VRAM breakdown via `scripts/estimate_vram.py` so obvious OOM configurations are caught immediately. `DATASET` also accepts `wikitext`, `openwebtext`, and `text8` (pass `MAX_EXAMPLES=0` for `text8`); see `config.yaml` for every override.

A 1,000-step `gpt-10m` run is fast enough to validate the full pipeline and moves the model from uniform token predictions into fluent local phrasing, though narratives stay shallow. Multi-sentence story coherence on TinyStories scales with parameters and steps together and begins showing up around `gpt-25m` trained for 3,000 steps:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

The architecture selected here is written into `config.json` and loaded automatically by stages 02–05; trainers reject dimension mismatches rather than silently adapting shapes. If you override `MAX_STEPS`, `SAVE_DIR`, or `TOKENIZER`, pass the matching paths into stage 02.
