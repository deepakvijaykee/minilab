# 04 Preference imported model

Stage 04 runs preference fine-tuning via Direct Alignment Algorithms (`scripts/preference.py`) on the stage 03 SFT checkpoint.

```bash
bash recipes/hf_to_native/04_preference_imported/run.sh
```

## Why SimPO is the default at 135M+

Defaults run SimPO on 200 HH-RLHF preference pairs starting from `SFT_CHECKPOINT=checkpoints/imported/${MODEL}-sft/step_100` (`MODEL=smollm2-135m`) for 50 steps (`BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=5`, `BETA=0.1`), saving to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

Unlike `recipes/local_training/03_preference_tiny/` (which defaults to DPO on a 7.3M model), this stage defaults to reference-free `simpo` so it fits comfortably on an 8 GB GPU. At 135M+ parameters, keeping a frozen reference policy in GPU memory alongside fp32 weights, gradients, and AdamW states can approach 8 GB. SimPO drops the frozen reference model and optimizes the length-averaged chosen-vs-rejected log-probability gap scaled by `BETA` with a target margin (`--simpo-gamma`).

## Switching to reference-policy methods

When you have extra VRAM and want an explicit KL penalty against the frozen SFT checkpoint, switch to `dpo`, `ipo`, or `kto`:

```bash
ALGORITHM=dpo bash recipes/hf_to_native/04_preference_imported/run.sh
```

For `dpo`, `ipo`, and `kto`, `resolve_reference_path` in `minilab/alignment.py` uses `SFT_CHECKPOINT` as the frozen reference policy. If you run `ALGORITHM=kto`, also set an even `BATCH_SIZE >= 2` (for example `BATCH_SIZE=2`), since KTO splits each preference pair into two binary rows and rejects odd batch sizes. `ALGORITHM=repo` omits `--beta` automatically in `run.sh`. Whenever you change `ALGORITHM` or `MAX_STEPS`, pass the saved step path as `POLICY_CHECKPOINT` into stage 05.
