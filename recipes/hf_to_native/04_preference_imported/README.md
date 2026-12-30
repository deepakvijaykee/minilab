# 04 Preference imported model

Stage 04 applies native Minilab preference optimization (`scripts/preference.py`) to the SFT checkpoint from stage 03.

```bash
bash recipes/hf_to_native/04_preference_imported/run.sh
```

## Why SimPO is the default at 135M+

Defaults run SimPO on 200 HH-RLHF pairs starting from `SFT_CHECKPOINT=checkpoints/imported/${MODEL}-sft/step_100` (`MODEL=smollm2-135m`) for 50 steps (`BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=5`, `BETA=0.1`), saving to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

Unlike `recipes/local_training/03_preference_tiny/` (which defaults to DPO on a 7.3M model), this stage defaults to reference-free `simpo` to keep memory comfortable on an 8 GB GPU. At 135M+ parameters, holding a second frozen copy of the weights alongside fp32 weights, gradients, and AdamW states can push right up against 8 GB of VRAM; SimPO replaces the explicit reference forward with length-averaged log-probabilities and a target margin.

## Switching to reference-anchored objectives

When you have extra VRAM and want an explicit KL anchor back to the SFT distribution, switch to `dpo`, `ipo`, or `kto`:

```bash
ALGORITHM=dpo bash recipes/hf_to_native/04_preference_imported/run.sh
```

For reference-anchored methods, `resolve_reference_path` in `minilab/alignment.py` uses `SFT_CHECKPOINT` as the frozen reference so KL measures movement away from the policy immediately prior to preference tuning. If you run `ALGORITHM=kto`, also set an even `BATCH_SIZE >= 2` (for example `BATCH_SIZE=2`), since KTO splits each pair into two binary rows and rejects odd batch sizes. `ALGORITHM=repo` omits `--beta` automatically in `run.sh`. Whenever you change `ALGORITHM` or `MAX_STEPS`, pass the saved step path as `POLICY_CHECKPOINT` into stage 05.
