# Expected signals

At startup, reference-using algorithms print both `Trainable:` and `Frozen reference:`, while `dapo` omits `Frozen reference:`. Checkpoints save under `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` copied to the parent save root and per-step RL telemetry written to `online_rl_metrics.jsonl`.

At the end of training, `scripts/grpo.py` prints up to five held-out GSM8K examples and ends with `gsm8k subset (20) accuracy: <correct>/<total> = <pct>%` (or `gsm8k accuracy: ...` with `EVAL_EXAMPLES=0`). Twenty-five steps with two generations per prompt mainly confirms that the rollout, verifier, and update loop run cleanly on imported weights; single-digit accuracy fluctuates widely across seeds at this budget.

If rollouts come back empty across every prompt, the policy is emitting EOS immediately. That usually means either the SimPO checkpoint collapsed toward empty outputs or `MAX_NEW_TOKENS` is too small for the prompt template. Raise `MAX_NEW_TOKENS` and inspect samples from stage 04 (or point `POLICY_CHECKPOINT` directly at stage 03's SFT checkpoint).
