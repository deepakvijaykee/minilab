# 04 GRPO tiny math

Whereas stage 03 trains offline on static preference pairs, stage 04 runs online Reinforcement Learning with Verifiable Rewards (RLVR) on GSM8K math word problems via `scripts/grpo.py`. On each step, the policy $\pi_\theta$ samples a group of $G$ completions per prompt (`NUM_GENERATIONS`), scores each completion with the deterministic GSM8K verifier (`#### <number>`), and takes a policy-gradient update.

```bash
bash recipes/local_training/04_grpo_tiny_math/run.sh
```

## Defaults, memory scaling, and group size

Defaults start from stage 02's SFT checkpoint (`SFT_CHECKPOINT=checkpoints/local_training/sft/step_500`) and run GRPO for 100 steps on 500 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=20`, `EVAL_EXAMPLES=50`). Outputs save to `checkpoints/local_training/${ALGORITHM}/step_<MAX_STEPS>`. Override `SFT_CHECKPOINT` to start from a preference checkpoint instead; see `config.yaml` for all overrides.

Both `estimate_vram.py` and `scripts/grpo.py`'s `RL budget summary` print before training begins. Because the policy update scores and backpropagates through all `BATCH_SIZE * NUM_GENERATIONS` completions across 4 inner epochs per rollout under default GRPO, GPU memory and wall time scale directly with `BATCH_SIZE`, `NUM_GENERATIONS`, and `MAX_NEW_TOKENS`.

When scaling beyond the quick sanity check, raise `NUM_GENERATIONS` ($G$) before adding more steps:

```bash
NUM_GENERATIONS=8 MAX_STEPS=200 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

GRPO computes group-normalized advantages across the $G$ completions for each prompt, using the group mean $\mu$ and population standard deviation $\sigma$:

```math
A_i =
\begin{cases}
\dfrac{r_i - \mu}{\sigma}, & \sigma > 0, \\[6pt]
0, & \sigma = 0.
\end{cases}
```

Whenever all $G$ completions receive the same reward (all `0` or all `1`), $\sigma = 0$, every advantage is `0`, and that prompt contributes no policy gradient. At $G = 2$, ties happen on most prompts for a tiny model; increasing $G$ to `4` or `8` yields far more mixed-reward groups per step.

## Comparing policy-gradient algorithms

Override `ALGORITHM=` to run other online RL methods on the same starting policy and verifier:

```bash
ALGORITHM=rloo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=gspo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=dapo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=ppo bash recipes/local_training/04_grpo_tiny_math/run.sh
```

- `rloo` (REINFORCE Leave-One-Out): unclipped policy gradient with 1 inner epoch per rollout instead of 4, using a sequence-level KL penalty against $\pi_{\mathrm{ref}}$ and a leave-one-out baseline.
- `gspo`: sequence-level clipped importance ratios with a KL penalty against $\pi_{\mathrm{ref}}$.
- `dapo`: drops the reference policy and KL penalty ($\beta = 0$), uses asymmetric ratio clipping (`--clip-ratio-low`, `--clip-ratio-high`), and resamples zero-variance batches up to `dapo_max_resample=5` retries. On a weak checkpoint where nearly every rollout scores `0`, exhausting all 5 retries raises a `ValueError`; start from a stronger SFT checkpoint or increase `NUM_GENERATIONS`.
- `ppo`: actor-critic with a learned value head on the policy's hidden states and Generalized Advantage Estimation (GAE); `run.sh` omits `--num-generations` automatically.

Specifically, `rloo` subtracts the sequence-level KL penalty from each reward before centering against the other $G - 1$ completions in the group:

```math
\tilde{r}_i = r_i - \beta \log \frac{\pi_{\mathrm{old}}(y_i \mid x)}{\pi_{\mathrm{ref}}(y_i \mid x)},
\qquad
A_i = \tilde{r}_i - \frac{1}{G - 1}\sum_{j \ne i} \tilde{r}_j.
```
