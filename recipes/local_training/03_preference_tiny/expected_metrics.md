# Expected signals

## Saved artifacts and startup checks

Checkpoints write to `checkpoints/local_training/preference_<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` saved both inside the step folder and at its parent save root. Reference-anchored methods (`dpo`, `ipo`, `kto`) also save `ref_path.txt` so `--resume-from` restores the identical frozen reference.

At startup, `dpo`, `ipo`, and `kto` print both `Trainable:` and `Frozen reference:`, whereas reference-free methods print only `Trainable:`. Under `kto`, the reported example count is `2 * MAX_EXAMPLES` because every pair splits into two binary rows.

## Reading the preference loss and samples

When the trainable policy and frozen reference start from the same SFT checkpoint, initial log-probability differences are identically zero, so DPO loss starts near `ln(2) ≈ 0.693`. Batch-to-batch noise is normal at `BATCH_SIZE=2`; evaluate the trend over 50–100 steps. In DPO, IPO, and KTO, `beta` scales both the sigmoid argument and the strength of the implicit KL pull toward SFT: larger `beta` holds the policy tightly around SFT, while smaller `beta` permits larger drift and makes repetition or mode collapse more likely when overtraining on a small slice.

After training, `scripts/preference.py` samples from three prompts (`What makes a good friend?`, `How do I learn to cook?`, `Tell me about dogs.`) chosen to differ from the stage 02 SFT prompts. Preference tuning re-ranks responses the base model already assigns mass to; on a 7.3M TinyStories base over 300 steps, treat this run as a loss-path and reference-handling check, and move to `gpt-25m` or an imported checkpoint under `recipes/hf_to_native/` when studying qualitative preference shifts.
