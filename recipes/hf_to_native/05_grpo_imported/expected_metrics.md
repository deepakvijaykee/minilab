# Expected signals

This recipe writes three sets of outputs under `checkpoints/imported/<model>-<algorithm>/`:

- `step_<MAX_STEPS>/`: final checkpoint (`model.pt`, `config.json`, `model_type.txt`, `trainer_state.pt`, `run_meta.json`, `run_metrics.json`, plus `ref_path.txt` for reference-based algorithms and `value_head.pt` for `ppo`).
- `run_metrics.json`: duration, throughput, and CUDA peak memory.
- `online_rl_metrics.jsonl`: per-step RL telemetry (`reward_mean`, `reward_std_mean`, `reward_component_format_mean`, `reward_component_answer_mean`, and rollout latency; group algorithms also log `mixed_group_rate`, `all_zero_group_rate`, and policy stats such as `clip_fraction` and `kl_mean`).

At startup, `Trainable:` and `Frozen reference:` print before `RL budget summary` (`dapo` and other reference-free methods omit `Frozen reference:`). Because `scripts/grpo.py` logs to the `tqdm` progress bar every 50 steps (`log_every=50`), the default 25-step run does not print a `loss`/`lr` postfix on the bar; read per-step metrics from `online_rl_metrics.jsonl` instead.

After training, `scripts/grpo.py` evaluates `EVAL_EXAMPLES` (default 20) held-out GSM8K test problems with greedy decoding, prints up to five `Q / A` examples, and ends with `gsm8k subset (20) accuracy: <correct>/<total> = <pct>%` (or `gsm8k accuracy: ...` when `EVAL_EXAMPLES=0`). Twenty-five steps at `NUM_GENERATIONS=2` is a smoke check on imported weights; accuracy over 20 problems swings widely across seeds.

If completions print as empty strings, note that `minilab.generation.generate` always runs for `max_new_tokens` steps without stopping on EOS, while `HFTokenizer.decode` strips special tokens (`skip_special_tokens=True`). Blank outputs therefore mean the policy emitted only EOS or special tokens, usually because the upstream SimPO step destabilized it; try starting directly from recipe `03`'s SFT checkpoint via `POLICY_CHECKPOINT=...` or check the recipe `04` samples first.

If the model is working through math steps but getting cut off before `#### <number>` (`predicted=None`), raise `MAX_NEW_TOKENS` (for example to `128`). If you switch to `ALGORITHM=dapo` and nearly all rollouts score 0, dynamic sampling can fail after 5 zero-variance batches; increase `NUM_GENERATIONS` or start from a stronger SFT checkpoint.
