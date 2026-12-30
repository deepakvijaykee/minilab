# Expected signals

Policy loss oscillates rather than descending smoothly, because GRPO's
advantage is group-relative: it is the within-group z-score of the
verifier rewards. With `num_generations=2`, the advantage collapses to
zero whenever both rollouts in the group get the same verifier
score, which at this scale happens on most prompts. The non-trivial
loss steps are the prompts where the two rollouts genuinely disagreed,
and those are the only steps where the policy learns anything from the
verifier signal.

`Frozen reference:` prints at startup for every algorithm except DAPO.
DAPO removes the KL penalty entirely, and with it the reference model,
and relies on asymmetric `clip_ratio_low` and `clip_ratio_high` to
keep policy updates near the rollout distribution. RLOO sits between
the two: it drops the clip entirely and uses an unclipped REINFORCE
estimator with an unbiased leave-one-out baseline.

The eval block at the end of the run prints up to five
`Q/A/(predicted, expected, OK|WRONG)` lines and then a summary line of
the form `gsm8k subset (50) accuracy: <correct>/<total> = <pct>%`.
Setting `EVAL_EXAMPLES=0` drops the subset annotation (`gsm8k accuracy:
...`) and evaluates on the full split, which is slower but more
representative. Per-step RL telemetry (`reward_mean`, `mixed_group_rate`,
`all_zero_group_rate`, `kl_mean`, and reward components) is also written
to `checkpoints/local_training/<algorithm>/online_rl_metrics.jsonl`.

Single-digit accuracy after a hundred steps with two generations per
prompt is what the rollout budget predicts. The group-relative signal
only exists on prompts where the two rollouts disagree, and the way to
increase it is to lift `NUM_GENERATIONS` to four or eight rather than to
take more steps at group size two. Each step
becomes more expensive, but each step also carries far more gradient
information per unit of compute.

A clean zero across seeds means the SFT base is never producing an
answer the verifier can parse (`minilab/tasks/gsm8k.py` strictly
requires the `#### <number>` delimiter and does not fall back to the
last number in free-form text). GRPO is non-bootstrapping in that
situation: `online_rl_metrics.jsonl` shows `all_zero_group_rate` at
`1.0` and `mixed_group_rate` at `0.0`, the reward and advantage are
zero on every rollout, and the policy drifts only under
whatever KL the schedule imposes. The fix lives upstream, in recipe
02. Train SFT longer before tuning anything inside this recipe.
