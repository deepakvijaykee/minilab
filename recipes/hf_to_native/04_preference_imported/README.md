# 04 Preference imported model

Stage 04 runs preference fine-tuning via Direct Alignment Algorithms (`scripts/preference.py`) on the stage 03 SFT checkpoint.

```bash
bash recipes/hf_to_native/04_preference_imported/run.sh
```

## Why SimPO is the default at 135M+

Defaults run SimPO on 200 HH-RLHF preference pairs $(x, y_w, y_l)$ starting from `SFT_CHECKPOINT=checkpoints/imported/${MODEL}-sft/step_100` (`MODEL=smollm2-135m`) for 50 steps (`BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=5`, `BETA=0.1`), saving to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

Unlike `recipes/local_training/03_preference_tiny/` (which defaults to DPO on a 7.3M model), this stage defaults to reference-free `simpo` so it fits comfortably on an 8 GB GPU. At 135M+ parameters, keeping a frozen reference policy $\pi_{\mathrm{ref}}$ in GPU memory alongside fp32 weights, gradients, and AdamW states can approach 8 GB; SimPO drops $\pi_{\mathrm{ref}}$ and optimizes the length-averaged log-probability gap scaled by $\beta$ with a target margin $\gamma$ (`--simpo-gamma`).

## Switching to methods with a reference policy $\pi_{\mathrm{ref}}$

When you have extra VRAM and want an explicit KL penalty against the SFT policy $\pi_{\mathrm{ref}}$, switch to `dpo`, `ipo`, or `kto`:

```bash
ALGORITHM=dpo bash recipes/hf_to_native/04_preference_imported/run.sh
```

For `dpo`, `ipo`, and `kto`, `resolve_reference_path` in `minilab/alignment.py` uses `SFT_CHECKPOINT` as the frozen $\pi_{\mathrm{ref}}$. If you run `ALGORITHM=kto`, also set an even `BATCH_SIZE >= 2` (for example `BATCH_SIZE=2`), since KTO splits each pair into two binary rows and rejects odd batch sizes. `ALGORITHM=repo` omits `--beta` automatically in `run.sh`. Whenever you change `ALGORITHM` or `MAX_STEPS`, pass the saved step path as `POLICY_CHECKPOINT` into stage 05.
