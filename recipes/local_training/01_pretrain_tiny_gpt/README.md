# 01 Pretrain tiny GPT

Pretrains a small `GPT` model from scratch on TinyStories and saves the base checkpoint used by recipes `02` through `05`. Before launching training, `run.sh` calls `scripts/estimate_vram.py` with the same model and batch settings so you get a rough memory check upfront.

```bash
bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

By default, this trains `gpt-10m` (7.34M parameters with the 4k tokenizer) for 1,000 steps over 10,000 TinyStories examples at `BATCH_SIZE=8`, `SEQ_LEN=512`, `LR=3e-4`, and `WARMUP_STEPS=50`, with gradient checkpointing enabled. Checkpoints save to `checkpoints/local_training/lm/step_<MAX_STEPS>`. `DATASET` also accepts `wikitext`, `openwebtext`, and `text8` (pass `MAX_EXAMPLES=0` for `text8`); see `config.yaml` for all environment overrides.

A thousand steps on `gpt-10m` is sized for a fast pipeline check: samples pick up TinyStories phrasing, though stories are not yet coherent. For noticeably stronger text and a better starting point for SFT and preference tuning, bump both the preset and step count:

```bash
PRESET=gpt-25m MAX_STEPS=3000 bash recipes/local_training/01_pretrain_tiny_gpt/run.sh
```

The model architecture is saved in `config.json` and loaded automatically by downstream recipes. If you change `MAX_STEPS`, `SAVE_DIR`, or `TOKENIZER`, pass the matching paths into recipe `02`.
