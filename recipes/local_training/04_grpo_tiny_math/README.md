# 04 GRPO tiny math

Runs verifier-guided online RL (RLVR) on GSM8K math word problems via `scripts/grpo.py`. On each step, the trainer samples a group of completions per prompt, scores them with the deterministic GSM8K verifier (`#### <number>`), and updates the policy from the group-relative advantages.

```bash
bash recipes/local_training/04_grpo_tiny_math/run.sh
```

By default, this starts from recipe `02`'s SFT checkpoint (`checkpoints/local_training/sft/step_500`) and runs GRPO for 100 steps over 500 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=1e-5`, evaluating on `EVAL_EXAMPLES=50`). Outputs save under `checkpoints/local_training/${ALGORITHM}`; override `SFT_CHECKPOINT` to start from a preference checkpoint instead, and see `config.yaml` for all overrides.

Both `estimate_vram.py` and `scripts/grpo.py`'s `RL budget summary` print before training starts. Because the policy update computes log-probabilities and backpropagates through all `BATCH_SIZE * NUM_GENERATIONS` sequences together (for 4 inner epochs per rollout under GRPO), memory and runtime grow directly with `BATCH_SIZE`, `NUM_GENERATIONS`, and `MAX_NEW_TOKENS`.

When you have enough VRAM for a stronger run, raise `NUM_GENERATIONS` before adding more steps:

```bash
NUM_GENERATIONS=8 MAX_STEPS=200 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

GRPO advantages are within-group z-scores of the verifier rewards, so any prompt where every completion gets the same score produces zero gradient. With `NUM_GENERATIONS=2`, ties happen on most prompts at tiny scale; bumping group size to 4 or 8 produces far more non-zero gradient updates per step.

## Switching algorithms

Override `ALGORITHM=` to compare online RL variants:

```bash
ALGORITHM=rloo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=gspo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=dapo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=ppo bash recipes/local_training/04_grpo_tiny_math/run.sh
```

- `rloo`: unclipped REINFORCE with a leave-one-out baseline, sequence KL reward penalty, and 1 inner epoch per rollout instead of 4.
- `gspo`: sequence-level clipped ratios (default `clip_ratio=4e-4`) with frozen reference KL.
- `dapo`: drops the frozen reference and KL penalty (`kl_coef=0`), uses asymmetric clipping (`clip_ratio_low=0.2`, `clip_ratio_high=0.28`) with token-level loss aggregation, and dynamically resamples batches with zero reward variance (`max_resample=5`). On a very weak checkpoint where nearly every rollout scores 0, dynamic sampling can exhaust all 5 retries and raise a `ValueError`; start from a stronger SFT model or increase `NUM_GENERATIONS`.
- `ppo`: actor-critic with a value head and GAE (`run.sh` omits `--num-generations` automatically for `ppo`).
