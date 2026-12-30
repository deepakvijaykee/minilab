# Expected signals

## Saved files

`checkpoints/local_training/<algorithm>/` writes three sets of artifacts:

- `step_<MAX_STEPS>/`: weights, config, `trainer_state.pt`, `run_meta.json`, `run_metrics.json`, plus `ref_path.txt` for reference-using algorithms and `value_head.pt` for `ppo`.
- `run_metrics.json`: wall time, throughput, and CUDA peak memory.
- `online_rl_metrics.jsonl`: per-step RL telemetry (`reward_mean`, `reward_std_mean`, `mixed_group_rate`, `all_zero_group_rate`, `kl_mean`, `clip_fraction`, and per-component rewards).

## Reading RL telemetry and held-out accuracy

At startup, reference-using algorithms (`ppo`, `grpo`, `drgrpo`, `gspo`, `rloo`) print both `Trainable:` and `Frozen reference:`, while reference-free methods (`dapo`) omit `Frozen reference:`. Unlike supervised cross-entropy, RL policy loss fluctuates around zero even during healthy learning; read `reward_mean`, `mixed_group_rate`, and `kl_mean` in `online_rl_metrics.jsonl` to judge whether updates carry signal.

At the end of training, `scripts/grpo.py` runs greedy decoding (`temperature=0`) on `EVAL_EXAMPLES` held-out GSM8K problems, prints up to five examples, and summarizes `gsm8k subset (50) accuracy: <correct>/<total> = <pct>%`. Set `EVAL_EXAMPLES=0` to evaluate the full GSM8K test split (`gsm8k accuracy: ...`).

On a 7.3M TinyStories base with 100 steps and `NUM_GENERATIONS=2`, expect low single-digit accuracy or `0.0%`. This default run verifies the rollout, verifier, and update loop; measurable GSM8K accuracy improvements require a stronger starting checkpoint and larger groups (`NUM_GENERATIONS=4` or `8`).

Because `minilab/tasks/gsm8k.py` strictly requires the `#### <number>` delimiter and never falls back to matching the last number in free text, a starting checkpoint that never emits `#### <number>` gets reward 0 on every rollout. In `online_rl_metrics.jsonl`, that shows up immediately as `all_zero_group_rate=1.0` and `mixed_group_rate=0.0`, leaving only the KL penalty active. When that happens, inspect the printed completions and train SFT longer (or move to an imported pretrained checkpoint under `recipes/hf_to_native/`) so the initial policy visits parseable answers occasionally before launching RL. (For a full controlled study of this exact support-before-RL boundary at 0.6B scale, see [`research/README.md`](../../../research/README.md).)
