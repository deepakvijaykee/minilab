# Expected signals

This recipe writes three sets of outputs under `checkpoints/local_training/<algorithm>/`:

- `step_<MAX_STEPS>/`: final checkpoint (`model.pt`, `config.json`, `model_type.txt`, `trainer_state.pt`, `run_meta.json`, `run_metrics.json`, plus `ref_path.txt` for reference-using algorithms and `value_head.pt` for `ppo`).
- `run_metrics.json`: wall time, throughput, and CUDA peak memory.
- `online_rl_metrics.jsonl`: per-step RL telemetry (`reward_mean`, `reward_std_mean`, `reward_component_format_mean`, `reward_component_answer_mean`, and rollout latency; group algorithms also log `mixed_group_rate`, `all_zero_group_rate`, and policy stats such as `clip_fraction` and `kl_mean`).

At startup, reference-using algorithms (`ppo`, `grpo`, `drgrpo`, `gspo`, `rloo`) print both `Trainable:` and `Frozen reference:`, while reference-free methods such as `dapo` omit `Frozen reference:`. Unlike supervised loss, RL policy loss fluctuates around zero and does not decline smoothly, so check `reward_mean`, `mixed_group_rate`, and `kl_mean` in `online_rl_metrics.jsonl` to see whether learning is happening.

After training, `scripts/grpo.py` runs greedy decoding (`temperature=0`) on `EVAL_EXAMPLES` held-out GSM8K test problems, prints up to five examples with `(predicted=..., expected=..., OK|WRONG)`, and ends with `gsm8k subset (50) accuracy: <correct>/<total> = <pct>%`. Set `EVAL_EXAMPLES=0` to evaluate the full GSM8K test split (`gsm8k accuracy: ...`).

At 7.3M parameters, 100 steps, and `NUM_GENERATIONS=2`, expect low single-digit accuracy (or `0.0%` on weak seeds). That default budget verifies the rollout, verifier, and update loop; measurable accuracy gains need a stronger base model and larger rollout groups (`NUM_GENERATIONS=4` or `8`).

Because `minilab/tasks/gsm8k.py` strictly requires the `#### <number>` delimiter and never falls back to matching the last number in free-form text, a policy that never emits `#### <number>` gets reward 0 on every rollout. In that case `online_rl_metrics.jsonl` shows `all_zero_group_rate` at `1.0` and `mixed_group_rate` at `0.0`, leaving only the KL term active. Inspect the printed completions and train SFT longer (or switch to an imported pretrained checkpoint under `recipes/hf_to_native/`) so the starting policy produces parseable answers often enough to bootstrap RL.
