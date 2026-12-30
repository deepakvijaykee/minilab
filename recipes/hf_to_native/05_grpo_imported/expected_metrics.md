# Expected signals

Algorithms using a frozen reference policy (`ppo`, `grpo`, `drgrpo`, `gspo`, `rloo`) print both `Trainable:` and `Frozen reference:` at startup, while reference-free `dapo` omits `Frozen reference:`. Checkpoints save to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` copied to the parent save root and per-step RL metrics logged to `online_rl_metrics.jsonl`.

After training, `scripts/grpo.py` evaluates `EVAL_EXAMPLES` held-out GSM8K problems greedily, prints up to five examples, and summarizes `gsm8k subset (20) accuracy: <correct>/<total> = <pct>%` (or `gsm8k accuracy: ...` when `EVAL_EXAMPLES=0`). Twenty-five steps with `NUM_GENERATIONS=2` is a sanity check that online RLVR runs cleanly on imported weights. Single-digit accuracy fluctuates widely across seeds at this small budget.

If rollouts return empty strings across every prompt, the policy is emitting EOS immediately. That usually means either the SimPO checkpoint collapsed toward empty replies or `MAX_NEW_TOKENS` is too short for the prompt template. Increase `MAX_NEW_TOKENS` and inspect samples from stage 04, or point `POLICY_CHECKPOINT` directly at stage 03's SFT checkpoint.
