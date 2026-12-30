# Expected signals

Checkpoints write to `checkpoints/local_training/preference_<algorithm>/step_<MAX_STEPS>`, with `run_metrics.json` in both that directory and its parent save root. Reference-based methods (`dpo`, `ipo`, `kto`) also save `ref_path.txt` inside the step folder so `--resume-from` restores the same frozen reference.

At startup, `dpo`, `ipo`, and `kto` print both `Trainable:` and `Frozen reference:`; reference-free methods print only `Trainable:`. For `kto`, the reported example count is `2 * MAX_EXAMPLES` because each preference pair is split into two binary rows.

In DPO, when the policy starts from the same checkpoint as the reference, initial log-probability margins are zero and loss begins near `ln(2) ≈ 0.693`. Batch-to-batch noise is normal at `BATCH_SIZE=2`, so judge the trend over 50 to 100 steps. In DPO, IPO, and KTO, `beta` scales the implicit KL penalty against the SFT reference: a larger `beta` holds the policy closer to SFT, whereas a smaller `beta` permits larger drift and makes overfitting or repetition more likely if you train too long.

After training, `scripts/preference.py` samples from three prompts (`What makes a good friend?`, `How do I learn to cook?`, `Tell me about dogs.`). At 7.3M parameters and 300 steps on HH-RLHF, treat this mainly as a stability and wiring check; clear qualitative preference gains generally need a stronger base model such as `gpt-25m` or an imported HF checkpoint.
