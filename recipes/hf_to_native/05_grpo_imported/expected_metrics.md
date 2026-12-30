# Expected signals

Reference-using algorithms print both `Trainable:` and `Frozen reference:` at startup, while `dapo` omits `Frozen reference:`. Checkpoints save to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` copied to the parent save root and per-step RL telemetry logged in `online_rl_metrics.jsonl`.

After training, `scripts/grpo.py` evaluates `EVAL_EXAMPLES` held-out GSM8K problems greedily, prints up to five examples, and summarizes `gsm8k subset (20) accuracy: <correct>/<total> = <pct>%` (or `gsm8k accuracy: ...` when `EVAL_EXAMPLES=0`). Twenty-five steps with two generations per prompt verifies that the native RLVR loop runs cleanly on imported weights; single-digit accuracy fluctuates widely across seeds at this small rollout budget.

If rollouts return empty strings across every prompt, the policy is emitting EOS immediately. That usually traces back to either a SimPO checkpoint that collapsed toward empty responses or `MAX_NEW_TOKENS` being too short for the prompt template. Raise `MAX_NEW_TOKENS` and inspect samples from stage 04, or point `POLICY_CHECKPOINT` directly at stage 03's SFT checkpoint.
