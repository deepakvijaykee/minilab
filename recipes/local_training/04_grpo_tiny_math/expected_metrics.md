# Expected signals

## Saved files

`checkpoints/local_training/<algorithm>/` writes three outputs:

- `step_<MAX_STEPS>/`: checkpoint weights, config, `trainer_state.pt`, `run_meta.json`, `run_metrics.json`, plus `ref_path.txt` for reference-using algorithms and `value_head.pt` for `ppo`.
- `run_metrics.json`: wall time, throughput, and CUDA peak memory.
- `online_rl_metrics.jsonl`: per-step RL telemetry (`reward_mean`, `reward_std_mean`, `mixed_group_rate`, `all_zero_group_rate`, `kl_mean`, `clip_fraction`, and reward components).

## Reading the run

Reference-using algorithms (`ppo`, `grpo`, `drgrpo`, `gspo`, `rloo`) print both `Trainable:` and `Frozen reference:` at startup; reference-free methods like `dapo` omit `Frozen reference:`. Unlike supervised loss, RL policy loss oscillates around zero, so watch `reward_mean`, `mixed_group_rate`, and `kl_mean` in `online_rl_metrics.jsonl` to see whether learning is active.

After training, `scripts/grpo.py` decodes greedily (`temperature=0`) on `EVAL_EXAMPLES` held-out GSM8K problems, prints up to five examples, and ends with `gsm8k subset (50) accuracy: <correct>/<total> = <pct>%`. Set `EVAL_EXAMPLES=0` to run the full GSM8K test split (`gsm8k accuracy: ...`).

At 7.3M parameters, 100 steps, and `NUM_GENERATIONS=2`, expect low single-digit accuracy or `0.0%`. This budget checks that rollout generation, verification, and updates work end to end; real GSM8K gains need a stronger base checkpoint and larger rollout groups (`NUM_GENERATIONS=4` or `8`).

Because `minilab/tasks/gsm8k.py` strictly requires the `#### <number>` delimiter and never falls back to the last number in free text, a checkpoint that never emits `#### <number>` scores 0 on every rollout. When that happens, `online_rl_metrics.jsonl` shows `all_zero_group_rate=1.0` and `mixed_group_rate=0.0`, leaving only the KL term active. Inspect the printed completions and train SFT longer (or move to an imported pretrained checkpoint under `recipes/hf_to_native/`) so the starting policy produces parseable answers occasionally.
