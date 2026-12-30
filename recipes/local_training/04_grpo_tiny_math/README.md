# 04 GRPO tiny math

Whereas stage 03 learns from static chosen/rejected pairs, stage 04 runs online reinforcement learning from verifiable rewards (RLVR) on GSM8K math word problems via `scripts/grpo.py`. Each outer step samples a group of completions per prompt, scores each completion with the deterministic GSM8K verifier (`#### <number>`), and updates the policy using group-relative advantages.

```bash
bash recipes/local_training/04_grpo_tiny_math/run.sh
```

## Defaults, memory scaling, and group size

Defaults branch from stage 02's SFT checkpoint (`SFT_CHECKPOINT=checkpoints/local_training/sft/step_500`) and run GRPO for 100 steps on 500 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=20`, `EVAL_EXAMPLES=50`). Outputs write to `checkpoints/local_training/${ALGORITHM}/step_<MAX_STEPS>`. Override `SFT_CHECKPOINT` if you want RL to start from a preference-tuned checkpoint instead; see `config.yaml` for all overrides.

Both `estimate_vram.py` and `scripts/grpo.py`'s `RL budget summary` print before training starts. Because the policy update scores and backpropagates through all `BATCH_SIZE * NUM_GENERATIONS` completions together—across 4 inner epochs per rollout under default GRPO—memory and wall time grow directly with `BATCH_SIZE`, `NUM_GENERATIONS`, and `MAX_NEW_TOKENS`.

When scaling beyond the quick check, raise `NUM_GENERATIONS` before adding more steps:

```bash
NUM_GENERATIONS=8 MAX_STEPS=200 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

In GRPO, advantages are within-group z-scores of verifier rewards. Whenever every sampled completion for a prompt receives the same verdict (all 0 or all 1), every advantage collapses to zero and contributes no task gradient. At `NUM_GENERATIONS=2`, ties dominate on a tiny model; lifting group size to 4 or 8 sharply increases the fraction of prompts that yield mixed-reward groups and non-zero gradients per step.

## Comparing online RL algorithms

Override `ALGORITHM=` to test alternative estimators on the same starting checkpoint and verifier:

```bash
ALGORITHM=rloo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=gspo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=dapo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=ppo bash recipes/local_training/04_grpo_tiny_math/run.sh
```

- `rloo`: unclipped REINFORCE with an unbiased leave-one-out baseline, sequence-level KL penalty, and 1 inner epoch per rollout instead of 4 (trading sample reuse for fresher rollouts).
- `gspo`: sequence-level clipped importance ratios paired with a frozen reference KL.
- `dapo`: removes the frozen reference and KL penalty (`--kl-coef 0`), constrains policy drift via asymmetric clipping (`--clip-ratio-low`, `--clip-ratio-high`), and dynamically resamples zero-variance batches (up to `dapo_max_resample=5` retries). On a weak checkpoint where nearly every rollout scores 0, exhausting all 5 retries raises a `ValueError`; start from a stronger SFT checkpoint or raise `NUM_GENERATIONS`.
- `ppo`: actor-critic with a learned value head and GAE (`run.sh` omits `--num-generations` automatically).
