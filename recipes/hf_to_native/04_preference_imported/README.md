# 04 Preference imported model

Runs native Minilab preference optimization (`scripts/preference.py`) on the SFT checkpoint from recipe `03`.

```bash
bash recipes/hf_to_native/04_preference_imported/run.sh
```

By default, this runs SimPO on 200 HH-RLHF pairs starting from `checkpoints/imported/${MODEL}-sft/step_100` (`MODEL=smollm2-135m`), training for 50 steps at `BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=5`, and `BETA=0.1`. Checkpoints save to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>` (see `config.yaml` for defaults).

This recipe defaults to `simpo` instead of `dpo` to keep VRAM comfortable on an 8 GB GPU. SimPO scores length-averaged log-probabilities with a target margin and avoids loading a frozen copy of the 135M+ reference weights.

If you have enough memory and want a reference-anchored objective, switch to `dpo`, `ipo`, or `kto`:

```bash
ALGORITHM=dpo bash recipes/hf_to_native/04_preference_imported/run.sh
```

For reference-based methods, `resolve_reference_path` uses `SFT_CHECKPOINT` as the frozen reference model. If you run `ALGORITHM=kto`, also set an even `BATCH_SIZE >= 2` (for example `BATCH_SIZE=2`). `ALGORITHM=repo` does not take `--beta` and `run.sh` omits it automatically. If you change `ALGORITHM` or `MAX_STEPS` here, pass the saved step directory as `POLICY_CHECKPOINT` into recipe `05`.
