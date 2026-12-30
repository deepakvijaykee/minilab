# 03 Preference tiny

Runs offline preference optimization on the stage 02 SFT checkpoint via `scripts/preference.py`.

```bash
bash recipes/local_training/03_preference_tiny/run.sh
```

## Defaults and overrides

Defaults run DPO on 1,000 Anthropic HH-RLHF pairs starting from `SFT_CHECKPOINT=checkpoints/local_training/sft/step_500`, for 300 steps (`BATCH_SIZE=2`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=30`, `BETA=0.1`). Checkpoints save to `checkpoints/local_training/preference_${ALGORITHM}/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

Swap algorithms with `ALGORITHM=` and datasets with `DATASET=` (`hh` or `ultrafeedback`):

```bash
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
ALGORITHM=orpo DATASET=ultrafeedback bash recipes/local_training/03_preference_tiny/run.sh
```

## Reference-based vs. reference-free options

- **Reference-based (`dpo`, `ipo`, `kto`):** load a frozen copy of `SFT_CHECKPOINT` under `torch.no_grad()`, roughly doubling resident model weights without adding backprop activations. `kto` splits each pair into two binary rows (desirable/undesirable) and requires an even `BATCH_SIZE >= 2` (the default `2` works as-is).
- **Reference-free (`simpo`, `orpo`, `cpo`, `repo`):** skip the frozen reference model and use margin or length-normalized regularizers instead. `repo` does not take `--beta`, and `run.sh` omits it automatically.
