# Expected signals

## Saved files

`checkpoints/local_training/<algorithm>/` writes three outputs:

- `step_<MAX_STEPS>/`: weights, config, `trainer_state.pt`, `run_meta.json`, `run_metrics.json`, plus `ref_path.txt` for algorithms using $\pi_{\mathrm{ref}}$ and `value_head.pt` for `ppo`.
- `run_metrics.json`: wall time, throughput, and peak CUDA memory.
- `online_rl_metrics.jsonl`: per-step RL metrics (`reward_mean`, `reward_std_mean`, `mixed_group_rate`, `all_zero_group_rate`, `kl_mean`, `clip_fraction`, and per-component rewards).

## Reading RL metrics and held-out accuracy

At startup, methods with a reference policy (`ppo`, `grpo`, `drgrpo`, `gspo`, `rloo`) print both `Trainable:` and `Frozen reference:`, while reference-free methods (`dapo`) omit `Frozen reference:`. Unlike supervised cross-entropy, policy-gradient loss fluctuates around zero even when training works; monitor `reward_mean`, `mixed_group_rate`, and `kl_mean` in `online_rl_metrics.jsonl` to see whether the model is learning.

After training, `scripts/grpo.py` decodes greedily (`temperature=0`) on `EVAL_EXAMPLES` held-out GSM8K problems, prints up to five examples, and summarizes `gsm8k subset (50) accuracy: <correct>/<total> = <pct>%`. Set `EVAL_EXAMPLES=0` to evaluate the entire GSM8K test split (`gsm8k accuracy: ...`).

On a 7.3M TinyStories base with 100 steps and $G = 2$ (`NUM_GENERATIONS=2`), expect low single-digit accuracy or `0.0%`. This default run confirms that sampling, verification, and updates work end to end; real GSM8K gains require a stronger starting checkpoint and larger group size (`NUM_GENERATIONS=4` or `8`).

Because `minilab/tasks/gsm8k.py` strictly requires the `#### <number>` delimiter and never falls back to matching the last number in free text, a checkpoint that never outputs `#### <number>` gets reward `0` on every rollout. In `online_rl_metrics.jsonl`, that shows up immediately as `all_zero_group_rate=1.0` and `mixed_group_rate=0.0`, leaving only the KL penalty active. Inspect the printed completions and run more SFT (or switch to an imported pretrained checkpoint under `recipes/hf_to_native/`) so the policy produces parseable answers occasionally before starting RLVR. For a detailed study of cold-start SFT and zero-variance groups on Qwen3-0.6B, see [`research/README.md`](../../../research/README.md).
