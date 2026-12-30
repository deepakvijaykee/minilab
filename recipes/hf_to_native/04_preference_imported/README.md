# 04 Preference imported model

Runs native Minilab preference optimization (`scripts/preference.py`) on the stage 03 SFT checkpoint.

```bash
bash recipes/hf_to_native/04_preference_imported/run.sh
```

## Defaults and overrides

Defaults run SimPO on 200 HH-RLHF pairs starting from `SFT_CHECKPOINT=checkpoints/imported/${MODEL}-sft/step_100` (`MODEL=smollm2-135m`), training for 50 steps (`BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=5`, `BETA=0.1`). Checkpoints save to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

This recipe defaults to `simpo` instead of `dpo` to keep VRAM comfortable on an 8 GB GPU: SimPO scores length-averaged log-probabilities with a margin and avoids holding a frozen 135M+ reference copy alongside the trainable weights.

If you have extra memory and want a reference-anchored objective, switch to `dpo`, `ipo`, or `kto`:

```bash
ALGORITHM=dpo bash recipes/hf_to_native/04_preference_imported/run.sh
```

For reference-based methods, `resolve_reference_path` uses `SFT_CHECKPOINT` as the frozen reference model. When running `ALGORITHM=kto`, also set an even `BATCH_SIZE >= 2` (for example `BATCH_SIZE=2`), since KTO rejects odd batch sizes. `ALGORITHM=repo` omits `--beta` automatically in `run.sh`. If you change `ALGORITHM` or `MAX_STEPS` here, pass the saved step path as `POLICY_CHECKPOINT` into stage 05.
