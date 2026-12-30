# 01 Pretrain tiny GPT

Pretrains a small `GPT` language model from scratch on TinyStories, producing the base checkpoint used by stages 02 through 05. `run.sh` prints a rough VRAM estimate via `scripts/estimate_vram.py` before starting training.

```bash
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

## Defaults and overrides

Defaults train `gpt-10m` (7.34M parameters with the 4k tokenizer) for 1,000 steps on 10,000 TinyStories examples (`SEQ_LEN=512`, `BATCH_SIZE=8`, `LR=3e-4`, `WARMUP_STEPS=50`, gradient checkpointing enabled), saving to `checkpoints/local_training/lm/step_1000`. `DATASET` also accepts `wikitext`, `openwebtext`, and `text8` (pass `MAX_EXAMPLES=0` for `text8`). See `config.yaml` for all overrides.

A 1,000-step `gpt-10m` run is fast and picks up basic TinyStories phrasing, though stories stay fragmented. For coherent multi-sentence stories and a stronger starting point for SFT and preference tuning, bump both preset and steps:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

The architecture chosen here is saved in `config.json` and reused automatically downstream; trainers refuse to load a checkpoint if model dimensions disagree. If you change `MAX_STEPS`, `SAVE_DIR`, or `TOKENIZER`, pass the updated paths into stage 02.
