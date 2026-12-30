# Expected signals

Checkpoints save to `checkpoints/local_training/preference_<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` in both that directory and its parent save root. Reference-based methods (`dpo`, `ipo`, `kto`) also write `ref_path.txt` inside the step directory so `--resume-from` restores the same frozen reference.

At startup, `dpo`, `ipo`, and `kto` print both `Trainable:` and `Frozen reference:`, while reference-free methods print only `Trainable:`. For `kto`, the reported example count is `2 * MAX_EXAMPLES` because each pair splits into two binary rows.

In DPO, starting the policy and reference from the same checkpoint puts initial log-probability margins at zero, so loss starts near `ln(2) ≈ 0.693`. Step-to-step jitter is normal at `BATCH_SIZE=2`; judge progress over 50–100 steps. In DPO, IPO, and KTO, `beta` controls the strength of the implicit KL pull toward the SFT reference: a larger `beta` keeps the policy closer to SFT, while a smaller `beta` allows larger drift and increases the chance of repetition or mode collapse on small datasets.

After training, `scripts/preference.py` samples from three prompts (`What makes a good friend?`, `How do I learn to cook?`, `Tell me about dogs.`) chosen to differ from the SFT eval prompts. On a 7.3M base over 300 steps, this mainly checks that the preference loss and reference handling run cleanly; noticeable qualitative shifts usually need `gpt-25m` or an imported pretrained model.
