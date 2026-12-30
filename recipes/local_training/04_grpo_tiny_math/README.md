# 04 GRPO tiny math

Whereas stage 03 trains offline on static preference pairs, stage 04 runs online Reinforcement Learning with Verifiable Rewards (RLVR) on GSM8K math word problems via `scripts/grpo.py`. On each step, the rollout policy $\pi_{\mathrm{old}}$ samples $G$ completions per prompt (`NUM_GENERATIONS`), the deterministic GSM8K verifier (`#### <number>`) scores each completion with a binary reward, and the trainer updates the trainable policy $\pi_\theta$.

```bash
bash recipes/local_training/04_grpo_tiny_math/run.sh
```

## Defaults, memory scaling, and group size

Defaults start from stage 02's SFT checkpoint (`SFT_CHECKPOINT=checkpoints/local_training/sft/step_500`) and run GRPO for 100 steps on 500 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=20`, `EVAL_EXAMPLES=50`). Outputs save to `checkpoints/local_training/${ALGORITHM}/step_<MAX_STEPS>`. Override `SFT_CHECKPOINT` to start from a preference checkpoint instead, and see `config.yaml` for all overrides.

Both `estimate_vram.py` and `scripts/grpo.py`'s `RL budget summary` print before training begins. Because default GRPO scores and backpropagates through all `BATCH_SIZE * NUM_GENERATIONS` completions across 4 inner epochs per rollout, GPU memory and wall time scale directly with `BATCH_SIZE`, `NUM_GENERATIONS`, and `MAX_NEW_TOKENS`.

When scaling beyond the quick sanity check, raise `NUM_GENERATIONS` ($G$) before adding more steps:

```bash
NUM_GENERATIONS=8 MAX_STEPS=200 bash recipes/local_training/04_grpo_tiny_math/run.sh
```

For a prompt $x$, the rollout policy draws $G$ completions $y_i$ and scores each with a binary verifier reward $r_i$ (for $i = 1, \dots, G$). GRPO then computes the group mean $\mu$, population standard deviation $\sigma$, and standardized advantage $A_i$:

```math
\begin{aligned}
\mu &= \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma = \sqrt{\frac{1}{G}\sum_{j=1}^{G} (r_j - \mu)^2}, \\[8pt]
A_i &=
\begin{cases}
\dfrac{r_i - \mu}{\sigma}, & \sigma \gt 0, \\[6pt]
0, & \sigma = 0.
\end{cases}
\end{aligned}
```

GRPO then runs 4 inner epochs minimizing a clipped token-level ratio loss averaged by completion length, plus a per-token KL penalty weighted by $\beta$ (`--kl-coef`, default `0.1`) against the frozen reference policy $\pi_{\mathrm{ref}}$. Whenever all $G$ completions earn the same reward (all `0` or all `1`), $\sigma$ is zero, every advantage is `0`, and that prompt contributes no policy gradient. At `NUM_GENERATIONS=2`, ties happen on most prompts for a tiny model, so raising $G$ to `4` or `8` produces far more mixed-reward groups per step.

## Comparing policy-gradient algorithms

Override `ALGORITHM=` to run other online RL methods on the same starting policy and verifier:

```bash
ALGORITHM=drgrpo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=rloo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=gspo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=dapo bash recipes/local_training/04_grpo_tiny_math/run.sh
ALGORITHM=ppo bash recipes/local_training/04_grpo_tiny_math/run.sh
```

- `drgrpo`: drops division by $\sigma$ (using mean-centered advantages $r_i - \mu$) and replaces per-completion length averaging with division by the fixed generation budget (`MAX_NEW_TOKENS`), keeping GRPO's clipped surrogate and KL penalty.
- `rloo` (REINFORCE Leave-One-Out): unclipped policy gradient with 1 inner epoch per rollout instead of 4, using a sequence-level KL penalty against $\pi_{\mathrm{ref}}$ and a leave-one-out baseline.
- `gspo`: sequence-level clipped importance ratios (length-normalized geometric mean of token ratios, default clip ratio `4e-4`) plus a per-token KL penalty against $\pi_{\mathrm{ref}}$.
- `dapo`: drops the reference policy and KL penalty ($\beta = 0$), uses asymmetric token clipping (`--clip-ratio-low`, `--clip-ratio-high`), averages loss across all generated tokens in the batch, and resamples zero-variance prompt groups up to `dapo_max_resample=5` retries. On a weak checkpoint where nearly every rollout scores `0`, exhausting all 5 retries raises a `ValueError`, so start from a stronger SFT checkpoint or raise `NUM_GENERATIONS`.
- `ppo`: actor-critic with a learned value head on the policy's hidden states and Generalized Advantage Estimation (GAE). `run.sh` omits `--num-generations` automatically.

Specifically, `rloo` subtracts a sequence-level KL penalty from each reward $r_i$ before centering against the other completions in the group:

```math
\tilde{r}_i = r_i - \beta \log \frac{\pi_{\mathrm{old}}(y_i \mid x)}{\pi_{\mathrm{ref}}(y_i \mid x)},
\qquad
A_i = \tilde{r}_i - \frac{1}{G - 1}\sum_{j \ne i} \tilde{r}_j.
```
