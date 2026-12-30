# 04 GRPO tiny math

Runs verifier-guided online RL (RLVR) on GSM8K math problems via `scripts/grpo.py`. Each outer step samples a group of completions per prompt, scores them with the deterministic GSM8K verifier (`#### <number>`), and updates the policy from the group-relative advantages.

```bash
bash recipes/local_training/04_grpo_tiny_math/run.sh
```

## Defaults and overrides

Defaults start from `SFT_CHECKPOINT=checkpoints/local_training/sft/step_500` and run GRPO for 100 steps on 500 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=20`, evaluating on `EVAL_EXAMPLES=50`). Outputs go to `checkpoints/local_training/${ALGORITHM}/step_<MAX_STEPS>`. Override `SFT_CHECKPOINT` if you want to start from a preference checkpoint instead; see `config.yaml` for all overrides.

Both `estimate_vram.py` and `scripts/grpo.py`'s `RL budget summary` print before training starts. Because the update computes log-probabilities and backpropagates across all `BATCH_SIZE * NUM_GENERATIONS` completions (for 4 inner epochs per rollout under GRPO), VRAM and wall time scale directly with `BATCH_SIZE`, `NUM_GENERATIONS`, and `MAX_NEW_TOKENS`.

When scaling beyond the quick smoke test, raise `NUM_GENERATIONS` before adding more steps:

```bash
NUM_GENERATIONS=8 MAX_STEPS=200 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

GRPO computes advantages as within-group z-scores, so any prompt where all completions tie on reward yields zero gradient. With `NUM_GENERATIONS=2`, ties happen on most prompts at tiny scale; bumping group size to 4 or 8 produces far more mixed-reward groups per step.

## Switching algorithms

Override `ALGORITHM=` to run other online RL methods:

```bash
ALGORITHM=rloo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=gspo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=dapo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=ppo bash recipes/local_training/04_grpo_tiny_math/run.sh
```

- `rloo`: unclipped REINFORCE with a leave-one-out baseline, sequence KL penalty, and 1 inner epoch per rollout.
- `gspo`: sequence-level clipped ratios with a frozen reference KL.
- `dapo`: drops the frozen reference and KL penalty (`--kl-coef 0`), uses asymmetric clipping (`--clip-ratio-low`, `--clip-ratio-high`), and dynamically resamples zero-variance batches (up to `dapo_max_resample=5` retries). On a weak starting checkpoint where nearly every rollout scores 0, exhausting all 5 retries raises a `ValueError`; start from a stronger SFT checkpoint or raise `NUM_GENERATIONS`.
- `ppo`: actor-critic with a value head and GAE (`run.sh` omits `--num-generations` automatically).
