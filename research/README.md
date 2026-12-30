# When Does Verifier-Guided RL Help a Small Tool-Using Model?

*A controlled study of reachability, retention, matched efficacy, and objective normalization on Qwen3-0.6B.*

## Summary

An on-policy RL update can reinforce a successful trajectory only when three conditions hold at once: the policy samples that trajectory at least occasionally, the environment exposes the intermediate state the next action depends on, and the verifier separates successes from failures within the same batch. Supervision, distillation, and RL act on different links in that chain. Supervision expands which trajectories the policy visits, RL shifts probability mass among trajectories already inside that support, and replay keeps existing skills from washing out during the handoff.

We tested this decomposition on a 0.6B instruction model (Qwen3-0.6B) solving an exact two-tool calculator task. Out of the box, the imported model had usable language and tool priors yet achieved zero strict successes. Format-only SFT produced sparse reward variation, after which online training reward climbed while held-out reward fell. Static two-tool curricula showed the right second tool call in isolation without conditioning on the returned output of the first tool. Replacing those examples with observation-conditioned trajectories raised two-tool success by 70.83 percentage points across three seeds, and biasing replay toward at-risk canonical skills kept prior behavior within our 5-point non-inferiority bound.

Once the policy could both solve the task and preserve prior skills, verifier-guided RL delivered repeatable held-out gains. At the first checkpoint passing a predeclared selector (SFT step 50), a 20-step RL run outperformed matched learning-rate-zero controls in all five seeds by 20.31 percentage points on average (95% CI [3.07, 37.56]) with zero retention regressions. Under that 20-step budget, even the weaker step-25 predecessor improved across all five seeds (+6.25 pp), showing that the apparent competence threshold depended on the finite sampling budget. Finally, a 2x2 factorial across advantage standardization and token-loss normalization reproduced positive learning in every arm and seed, while changing completion length (-5.30 tokens, 95% CI [-10.24, -0.37]) more clearly than reward.

## Framing the experiments

In a multi-turn tool environment, the prompt $x$, the policy $\pi_\theta$, and the tool environment jointly generate each trajectory: the policy emits a call, the tool returns an observation, and the next call depends on that observation. A terminal verifier scores only the finished episode. When a run appears to fail ("RL does nothing"), three very different mechanisms can look identical on a reward curve:

- The policy never samples a complete valid trajectory.
- The policy can solve some prompts, yet a finite rollout budget rarely captures mixed-reward groups.
- Updates raise target reward while degrading skills the starting checkpoint already handled reliably.

Each failure calls for a different fix. Extra RL steps cannot teach an action under an intermediate state the policy never conditions on properly, static demonstrations fail if they omit the environment transition, and target accuracy alone hides regressions on existing behavior.

We therefore structured the study as six sequential gates, advancing only after the active failure mode was diagnosed:

| Stage | Question | Measurement | Action on failure |
|---|---|---|---|
| Execution | Do the environment, verifier, and estimator work as coded? | deterministic tasks, verifier checks, nonzero gradients, checkpoint parity | fix code |
| Support | Can the policy emit the full target trajectory? | strict reward and pass@4 | change supervision or base model |
| On-policy signal | Do sampled groups disagree in reward? | mixed-group rate | change checkpoint, group size, or rollout budget |
| Retention | Are prior skills intact after supervision and RL? | frozen precision and capability suite | rebalance replay |
| Efficacy | Does gradient learning improve held-out reward? | learned minus matched `lr=0` control | change update or reject continuation |
| Mechanism | Which part of the objective drives the change? | controlled 2x2 factorial | run factorized comparison |

![Decision map for the complete experimental sequence](figures/study_decision_map.png)

*Figure 1. Complete decision record across the study. "Pass" indicates the predeclared gate for that stage was met, "Fail" indicates it was missed, "Unclear" marks an inconclusive interval or diagnostic, and a dash means the downstream stage was intentionally skipped. Infrastructure sanity runs confirm execution only and are kept separate from learning evidence.*

## Experimental setup

### Model, adaptation, and compute

- **Base model:** Qwen3-0.6B (`596,623,360` parameters) imported natively into Minilab. On the parity probe, native and Hugging Face fp32 logits matched to `4.48e-05` max absolute error and `4.02e-06` mean absolute error.
- **Adaptation:** query/value LoRA with rank 4 and alpha 8 for all adapted runs.
- **Supervised handoff:** the final canonical-biased replay curriculum ran for 100 optimizer steps with batch size 1, 4-step gradient accumulation, and learning rate `2e-5`. Throughout the competence map, an "SFT step" refers to one optimizer step along this fixed curriculum.
- **RL rollouts:** group size $K=4$ completions per prompt. Two-tool episodes used a three-stage rollout (first call, second call after the first observation, and final answer) with separate action credit, at most 64 generated tokens per stage, and learning rate `1e-5` on learned arms.
- **Hardware:** one NVIDIA L4 GPU.

### The two-tool calculator task

Each prompt asks for two chained additions. A valid trajectory looks like this:

```text
user:      Add 7 and 5, then add 3 to that result.
assistant: {"tool":"add","arguments":{"a":7,"b":5}}
tool:      12
assistant: {"tool":"add","arguments":{"a":12,"b":3}}
tool:      15
assistant: <answer>15</answer>
```

The verifier assigns terminal reward 1 only if every requirement holds simultaneously:

- both assistant tool calls are valid JSON in the exact expected envelope;
- both calls invoke the requested tool;
- the first call uses the two source operands from the prompt;
- the second call uses the returned intermediate observation and the final operand;
- both environment observations match the executed calls;
- the final answer uses the exact `<answer>...</answer>` envelope, gives the right value, and matches the second observation.

Any other trajectory gets reward 0. We logged intermediate diagnostics (JSON validity, tool selection, argument match, observation match, answer format, and grounding) to inspect failure modes, while keeping the strict binary endpoint as the sole reward.

### Mixed groups and advantage estimators

Given group rewards $r_1,\ldots,r_K$ for one prompt, the centered and standardized advantages are

```math
A_i^{\mathrm{centered}} = r_i - \bar r,
\qquad
\bar r = \frac{1}{K}\sum_{j=1}^{K} r_j,
```

```math
A_i^{\mathrm{standardized}} =
\frac{r_i-\bar r}{s_r + \epsilon}.
```

Whenever all $K$ rewards are 0—or all $K$ are 1—every centered advantage vanishes. A **mixed group** has at least one success and at least one failure. With a binary verifier, the mixed-group rate measures how often a batch actually carries a group-relative task gradient. A high mixed-group rate still does not guarantee improvement (finite sampling can miss rare wins, and updates can overfit or erode other skills), yet zero mixed groups guarantees zero task gradient.

At fixed group size $K=4$, the leave-one-out REINFORCE baseline reduces to a constant rescaling of the centered advantage:

```math
A_i^{\mathrm{LOO}}
= r_i - \frac{1}{K-1}\sum_{j\ne i}r_j
= \frac{K}{K-1}(r_i-\bar r)
= \frac{4}{3}A_i^{\mathrm{centered}}.
```

Because an unadjusted RLOO arm would mostly test a $4/3\times$ larger step size, we folded that identity into the analysis instead of running RLOO as a separate factorial corner.

### Matched controls and metrics

Every efficacy test paired each learned run with a **no-learning control** sharing the exact same starting checkpoint, training seed, prompt stream, sampling parameters, step count, checkpoint save/reload path, and evaluation protocol, differing only in setting learning rate to zero. The primary outcome is the paired seed-level difference in held-out strict reward:

```math
\Delta_s = \hat R_{s,\mathrm{learned}} - \hat R_{s,\mathrm{control}}.
```

Comparing against an `lr=0` continuation absorbs variance from sampling, reload, and continuation formatting that a raw pre/post check mixes together. We summarize paired seed effects with two-sided 95% Student-$t$ intervals (descriptive uncertainty ranges given $n=3$ or $n=5$ seeds). Retention non-inferiority bounds in Section 6 are computed over the larger record-level audit (576 paired evaluations), which gives tighter bounds than a three-seed average.

Three-seed runs used training seeds `17, 42, 73`; five-seed competence and objective runs added `101, 137`. Evaluation seeds and prompt blocks were kept separate from training and retired after each study so later blocks never reused earlier prompts.

Metrics tracked across experiments:

- **Strict reward / pass@1:** mean binary terminal reward across sampled trajectories.
- **pass@4:** fraction of prompts solved at least once in 4 samples.
- **Mixed-group rate:** fraction of 4-sample groups containing both 0 and 1 rewards.
- **Online vs. held-out reward:** reward on the training rollouts versus untouched evaluation prompts.
- **Retention:** canonical code repair, single-tool calculator use, and exact answer formatting, backed by a 576-record frozen audit with a `-5` percentage-point non-inferiority margin.
- **Diagnostics:** completion length, per-stage success, advantage distribution, clip fraction, entropy, KL, gradient norm, and GPU memory.

## Experimental results

### 1. Validating execution separately from learning

Before tuning any policy, we needed to know whether a zero-reward run indicated a bug in the trainer or a model that simply never solved the task.

Early engineering work verified deterministic task generation, hidden and metamorphic verifier checks, native weight conversion, LoRA parameter ownership, multi-turn action attribution, checkpoint metadata checks, and L4 execution. A 7.37M-parameter local sanity-check model ran two 10-step CUDA loops cleanly, but every rollout collapsed to repeated `s` tokens. Rewards, reward variance, and advantages stayed at zero: the trainer executed as intended, while the task gradient was identically zero.

Imported SmolLM2-135M and Qwen3-0.6B generated coherent code and tool-like text, yet both still got zero strict terminal reward. We dropped SmolLM2-135M and kept Qwen3-0.6B because it showed partial tool competence on the single-tool probe (intermediate stage scores from `0.25` to `0.75`) while failing on malformed closing envelopes. With zero terminal reward variance, we stopped the planned RL run before wasting compute.

### 2. Format SFT puts valid trajectories into support

Partial tool scores suggested that Qwen3-0.6B already understood much of the task but failed strict parsing at the end of its responses. To test whether format supervision alone could unlock reward variation, we ran 50 steps of `structured_output` SFT covering raw Python, tool calls, and `<answer>` envelopes. After fixing EOS termination in the evaluator, the pre-RL probe scored:

| Diagnostic | Result |
|---|---:|
| Strict single-tool terminal success | 15/16 = 93.75% |
| Exact answer format | 16/16 = 100% |
| Mixed four-sample groups | 25% |
| Code syntax | 4/4 |
| Code semantics (after visible-test fix) | 3/4 |

Mixed groups were now non-zero, clearing the support gate. A single-seed 10-step RL continuation stayed flat (`93.75%` to `93.75%`), which confirmed execution but could not separate policy learning from noise without a matched control.

![Reward signal formation and the online/held-out mismatch](figures/signal_and_evaluation.png)

*Figure 2. (A) Signal diagnostics across policy families: structured-output SFT brought strict success and mixed groups above zero. (B) On the three-seed harder-suite test, learned RL beat its `lr=0` control on the online training stream while losing on held-out strict reward. Lines connect the two measurements for each seed.*

### 3. Matched controls reverse the online reward signal

Next, we moved to a harder evaluation suite and compared SFT-only, learned RL, and `lr=0` controls across three seeds:

| Seed | SFT-only | Learned RL | No-learning control | Learned - control |
|---:|---:|---:|---:|---:|
| 17 | 59.375% | 56.250% | 59.375% | -3.125 pp |
| 42 | 65.625% | 62.500% | 65.625% | -3.125 pp |
| 73 | 68.750% | 62.500% | 68.750% | -6.250 pp |
| **Mean effect** |  |  |  | **-4.167 pp** |

Every seed had a negative held-out effect (mean `-4.167 pp`, paired 95% CI `[-8.65, +0.32]`). On the online training stream, however, learned minus control was positive in every seed (`+12.5`, `+10.0`, and `+5.0` points).

Tracking online verifier reward alone would have misread overfitting to a narrow rollout stream as real progress. Instead of running RL longer, we turned back to how the starting policy was supervised.

### 4. Static curricula miss the intermediate state

Three follow-up SFT variations tested whether broader or reweighted static datasets could unlock chained two-tool behavior:

| Intervention | Three-seed outcome | Decision |
|---|---|---|
| Broad hard-task curriculum (12 training code families) | Held-out challenge code rose from `12.5%` to `25.0%` in all seeds (below the declared 25-point threshold); chained reward stayed `0%` | Do not launch RL |
| Chain-weighted presentation SFT vs. basic SFT | Exact second-call arguments stayed `0%` in every seed; some canonical checks regressed | Reject curriculum |
| Seen / adjacent / fixed prompt diagnostic | Exact arguments stayed `0%` on sampled training rows, neighboring rows, and a fixed set in every seed | Change supervision unit |

The `0%` score on *seen training rows* ruled out a generalization issue. Presentation-only examples displayed tool-call syntax without showing the second call conditioned on the returned tool output from the first call, so the policy never learned the transition it actually faced during rollout.

### 5. Observation-conditioned trajectories unlock two-tool reachability

We replaced presentation-only data with full two-tool trajectories containing both tool observations, keeping the rest of the setup matched:

| Seed | Presentation-only SFT | Observation-conditioned SFT | Gain |
|---:|---:|---:|---:|
| 17 | 9.375% | 68.750% | +59.375 pp |
| 42 | 6.250% | 78.125% | +71.875 pp |
| 73 | 3.125% | 84.375% | +81.250 pp |
| **Mean** | **6.250%** | **77.083%** | **+70.833 pp** |

First- and second-call intermediate metrics climbed alongside terminal reward, confirming that conditioning on the returned observation fixed the missing transition. However, canonical code repair, single-tool use, and exact formatting regressed across all three seeds. The task was now reachable, yet retention failed.

### 6. Canonical-biased replay fixes retention

Mixing replay equally across task families kept two-tool reward high (`78.125%`, `71.875%`, and `78.125%`) and cleared small spot checks, yet failed the larger frozen audit (96 outcomes per checkpoint and seed; 576 paired records total):

- Seed-level canonical effects: `-10.417`, `-2.083`, and `+1.042` points (mean `-3.819`).
- One-sided 95% lower bound: `-7.787` points, violating the `-5`-point non-inferiority margin.

We rejected that checkpoint family and reweighted replay toward the skills that were slipping. The revised 1,200-record dataset contained 400 raw examples, 500 canonical examples (250 tool and 250 answer), and 300 two-tool stages (100 per trajectory stage). After 100 optimizer steps:

| Seed | Matched basic SFT | Canonical-biased replay | Gain |
|---:|---:|---:|---:|
| 17 | 9.375% | 65.625% | +56.250 pp |
| 42 | 6.250% | 81.250% | +75.000 pp |
| 73 | 3.125% | 78.125% | +75.000 pp |
| **Mean** | **6.250%** | **75.000%** | **+68.750 pp** |

On the same 576-record independent audit:

- Seed-level canonical effects: `-3.125`, `-1.042`, and `0` points (mean `-1.389`).
- One-sided 95% lower bound: `-3.353` points, cleanly above the `-5`-point margin.
- All candidate reward and formatting floors passed.

Replay weights had to track measured forgetting across skills rather than splitting data evenly by category name. These checkpoints were the first eligible for RL.

![Trajectory reachability and replay preservation](figures/curriculum_handoff.png)

*Figure 3. (A) Strict two-tool reward before and after switching from presentation-only SFT to observation-conditioned trajectories. (B) Independent 576-record canonical precision audit. Dots show seed effects, diamonds show means, and downward whiskers show the one-sided 95% lower bound against the -5-point margin. Only canonical-biased replay stayed above the margin.*

### 7. Initial 10-step RL run is inconclusive

The accepted canonical-replay checkpoints entered a three-seed, 10-step matched RL run (16 training prompts x 4 generations, evaluated on 8 fresh prompts x 4 generations). Learned minus control effects were `0`, `+6.25`, and `+9.375` points: mean `+5.208` points, 95% CI `[-6.65, +17.07]`. Two of three seeds were positive and every retention check passed.

Because the confidence interval spanned both modest loss and meaningful gain, we did not continue the same arms on the same prompt stream. Instead, we stepped back to map checkpoint competence across five fresh seeds with a predeclared selector and fresh prompt blocks.

### 8. Competence map and five-seed 20-step RL efficacy

We evaluated five independent canonical-replay SFT trajectories at steps `0, 25, 50, 75, 100`. Before inspecting results, we defined a checkpoint as selector-passing only if it satisfied all four criteria:

- mean held-out mixed-group rate `>= 20%` (8 prompts x 4 samples per seed);
- mean short-probe mixed-group rate `>= 20%` (5 `lr=0` steps over 16 prompts);
- at least 4 of 5 seeds showing at least one mixed group during the short probe;
- mean held-out pass@4 `>= 25%`.

| SFT step | Strict reward | pass@4 | Held-out mixed groups | Short-probe mixed groups | Selector |
|---:|---:|---:|---:|---:|---|
| 0 | 0.000% | 0.0% | 0.0% | 0.0% | Fail |
| 25 | 1.875% | 7.5% | 7.5% | 0.0% | Fail |
| 50 | 36.875% | 82.5% | 80.0% | 88.0% | First pass |
| 75 | 68.125% | 97.5% | 85.0% | 80.0% | Pass |
| 100 | 68.750% | 97.5% | 80.0% | 76.0% | Pass |

We then ran a fresh 20-step matched RL comparison (16 prompts x 4 samples per arm and seed) from both step 50 and its step-25 predecessor:

| Source checkpoint | Seed effects (learned - control) | Mean effect | Paired 95% CI | Retention |
|---|---|---:|---:|---|
| SFT step 25 | +6.25, +4.6875, +10.9375, +3.125, +6.25 pp | +6.250 pp | [+2.620, +9.880] | 1 seed regressed single-tool check |
| SFT step 50 | +14.0625, +28.125, +6.25, +40.625, +12.5 pp | +20.313 pp | [+3.069, +37.556] | All 5 seeds preserved |

Both levels improved over their `lr=0` controls in all five seeds. The difference-in-differences between step 50 and step 25 was `+14.063` points (95% CI `[-6.424, +34.549]`). Even though step 25 produced zero mixed groups in the 5-step probe, the 20-step rollout budget sampled enough rare successes for every seed to learn—though one seed lost single-tool retention. Step 50 was the first checkpoint where RL produced reliable gains while keeping all monitored prior skills intact.

![Competence map and matched RL efficacy](figures/competence_and_efficacy.png)

*Figure 4. (A) Five-seed competence map; the vertical dashed line marks step 50, the first checkpoint clearing the selector. (B) The earlier three-seed, 10-step estimate stayed inconclusive. (C) On the fresh 20-step block, both step 25 and step 50 beat matched controls in every seed, with full retention at step 50. Points are seed effects; diamonds and bars show means and two-sided 95% Student-t intervals.*

### 9. Factorizing advantage scaling and length normalization

Using the five step-50 checkpoints on a fresh 20-step block, we ran a 2x2 factorial crossing:

1. standardized vs. centered group advantages;
2. token loss normalized by realized response length vs. a fixed generation budget.

Every arm shared the same 20-step rollout budget and matched `lr=0` control. All four arms improved held-out strict reward in all five seeds and passed every retention check:

| Advantage | Token-loss normalization | Mean reward effect | Paired 95% CI | Positive seeds |
|---|---|---:|---:|---:|
| Standardized | Response mean | +17.188 pp | [+9.071, +25.304] | 5/5 |
| Centered | Response mean | +17.500 pp | [+7.665, +27.335] | 5/5 |
| Standardized | Fixed generation budget | +21.875 pp | [+12.272, +31.478] | 5/5 |
| Centered | Fixed generation budget | +22.188 pp | [+15.411, +28.964] | 5/5 |

The predeclared corner contrast—centered + fixed budget minus standardized + response mean—had seed-level reward differences of `+9.375`, `0`, `+4.6875`, `0`, and `+10.9375` points (mean `+5.00` pp, 95% CI `[-1.346, +11.346]`). No reward contrast excluded zero, so the experiment replicated the positive RL effect without ranking the four objectives by reward.

Completion length moved cleanly across all five seeds. Under the same primary contrast, centered + fixed budget shortened completions by `4.83`, `4.55`, `1.56`, `12.03`, and `3.53` tokens (mean `-5.30` tokens, 95% CI `[-10.235, -0.365]`), while `pass@4` was identical between the two corners in every seed. The objective choice altered response verbosity without changing how many prompts the model could solve.

![Objective-factorization results](figures/objective_factorization.png)

*Figure 5. (A) All four objective variants beat their matched `lr=0` controls on the fresh five-seed block. (B–C) Comparing centered + fixed budget against standardized + response mean left the reward difference unresolved while isolating shorter completions across all five seeds. Points are paired seed effects; diamonds and bars show means and two-sided 95% Student-t intervals.*

## Mechanisms and interpretation

### Policy support and probability reallocation

The task-directed component of an on-policy gradient is

```math
g(\theta) =
\mathbb{E}_{x,\tau\sim\pi_\theta}
\left[A(x,\tau)\nabla_\theta\log\pi_\theta(\tau\mid x)\right].
```

The verifier supplies $A(x,\tau)$, while $\pi_\theta$ controls which trajectories enter the expectation. At zero strict reward, every centered advantage vanishes. Observation-conditioned SFT shifted $\pi_\theta(\tau\mid x)$ so valid two-tool trajectories appeared in rollouts, giving RL non-zero contrast to reallocate probability mass toward working trajectories. Strong pretrained models can sometimes start inside that informative band (allowing RL without preliminary SFT), whereas this 0.6B model started outside it on an exact multi-turn protocol.

### State coverage in multi-turn supervision

A two-tool rollout factorizes as

```math
\pi(a_1\mid x)\;P(o_1\mid x,a_1)\;
\pi(a_2\mid x,a_1,o_1)\;P(o_2\mid \cdots)\;
\pi(a_3\mid x,a_1,o_1,a_2,o_2).
```

Presentation-only data displayed tokens resembling $a_2$ without conditioning on $(x, a_1, o_1)$, which is why the model failed even on training prompts. Including actual environment observations changed the supervised conditional distribution directly, explaining the `+70.83`-point jump. In longer agentic workflows, early tool calls shift every subsequent observation distribution, so flattened or final-answer-only demonstrations routinely miss the states the model will encounter at rollout time.

### Information per rollout budget

For a prompt with success probability $p_x$ and group size $K$, a binary-reward group is mixed with probability

```math
q_K(p_x) = 1 - p_x^K - (1 - p_x)^K.
```

Over a rollout budget of $B$ prompt groups, the expected number of informative groups is $B\,\mathbb{E}_x[q_K(p_x)]$. Three separate levers govern that count:

- SFT or distillation changes $p_x$;
- group size $K$ changes $q_K$ at fixed $p_x$;
- total rollout budget $B$ determines whether rare mixed groups appear often enough to drive updates.

Step 25 makes that coupling concrete: 5 probe steps missed mixed groups completely, while 20 training steps encountered enough rare successes for every seed to gain `+6.25 pp` on average. Competence, group size, and rollout budget interact jointly rather than forming a fixed SFT-step cutoff.

### Replay as an explicit constraint

Formally, the supervised handoff solves a constrained optimization problem:

```math
\max_\theta R_{\text{two-tool}}(\theta)
\quad\text{subject to}\quad
R_j(\theta) \ge R_j(\theta_0) - \delta_j
\quad\text{for each retained skill }j.
```

Trajectory-only SFT violated the constraints across all seeds, and equal-family replay violated the `-5`-point margin on the 576-record audit because forgetting was uneven across tasks. Canonical-biased replay put more weight on the active constraints while keeping the two-tool gain (`+68.75 pp`).

### Why matched controls and objective terms matter

On the hard suite (Section 3), every seed gained online reward while losing held-out reward. Pairing learned runs against `lr=0` continuations on identical prompt streams separated optimization over a fixed rollout buffer from true out-of-sample improvement.

In the 2x2 objective study (Section 9), dividing advantages by within-group standard deviation upweights low-variance groups, and dividing loss by realized response length changes per-token weighting as outputs grow or shrink. All four arms learned robustly, while removing both normalizers cut completion length by `5.30` tokens at identical `pass@4`.

### Connecting SFT, on-policy distillation, and sparse RL

These results point directly to a three-way comparison across feedback mechanisms:

- **Off-policy trajectory SFT** installs missing behaviors cheaply once examples cover the true environment states.
- **On-policy distillation** gives dense teacher feedback on student-generated states, reducing train-test mismatch even when terminal successes remain rare.
- **Verifier-guided RL** optimizes terminal correctness directly without forcing the student to match a teacher's phrasing once mixed groups exist.
- **Hybrid schedules** can combine dense teacher guidance for early state coverage with sparse RL once valid trajectories appear reliably.

## Relation to prior work

Viewing SFT and RL through policy occupancy reconciles "RL needs cold-start SFT" with "RL-zero works." [DeepSeek-R1](https://arxiv.org/abs/2501.12948) shows that a strong base model can already sample useful reasoning paths under large-scale RL, while the full R1 pipeline still relies on cold-start data and staged training. Our competence map reproduces the same dependency at 0.6B scale: supervision matters insofar as it places valid trajectories inside the rollout budget.

[Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) highlights base-policy dependence and traces a response-length bias to GRPO's length and group-dispersion normalizers. Our 2x2 factorial separates those effects empirically: all four arms improved held-out reward over `lr=0` controls, while dropping both normalizers shortened completions without resolving a reward difference.

[Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?](https://arxiv.org/abs/2504.13837) uses large-$k$ sampling to test whether RL discovers new reasoning modes or mainly sharpens probability onto modes the base already visits. Our experiments establish higher `pass@1` at $K=4$, which does not yet distinguish sharpening from support expansion; large-$k$ evaluation is the direct test.

On multi-turn state coverage, [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) trains on student rollouts to close the train-inference gap, [Step-wise On-policy Distillation for Small Language Model Agents](https://arxiv.org/abs/2605.07725) shows how early tool mistakes shift later states out of distribution, and [Self-Supervised On-Policy Distillation](https://arxiv.org/abs/2605.17497) extracts dense local supervision from correct-vs-wrong contrasts inside a mixed group.

Finally, [REINFORCE leave-one-out](https://arxiv.org/abs/2402.14740) and the [group-standard-deviation identity](https://arxiv.org/abs/2607.00152) justify our factorial design: at $K=4$, RLOO rescales centered advantages by a constant $4/3$, whereas standard-deviation scaling reweights prompts according to reward dispersion.

## Systems fixes that changed the measurements

Two implementation changes directly affected what could be measured:

1. **Streaming backward across rollout stages:** The initial multi-stage RL trainer kept 12 computation graphs alive simultaneously and OOMed on the L4's `21.62 GB` VRAM. Streaming backward freed each stage graph right after accumulating its gradient into the same optimizer step, bringing peak memory down to `4.49 GB` on the sanity run and `4.74-4.78 GB` on final runs while preserving exact gradient equivalence.
2. **Evaluator semantics:** We fixed EOS termination before reporting structured-output success, corrected code semantics after applying the intended visible tests, and added `lr=0` controls once raw pre/post numbers proved ambiguous.

In small-scale RL experiments, memory layout, checkpoint resume fidelity, and evaluator rules directly define the estimator being tested.

## Limitations and open variables

- **Narrow transfer axes:** All results come from one 0.6B model, Q/V LoRA, a two-step calculator grammar, and binary terminal reward. Larger models, full-parameter updates, longer tool chains, heterogeneous tools, and graded rewards remain untested.
- **Small-sample resolution:** Paired 3- and 5-seed intervals expose seed variance cleanly, yet the early 10-step run and later 20-step runs changed checkpoints, prompt blocks, seed counts, and rollout budgets together. A single common grid is needed to estimate the competence-by-budget interaction directly, and more seeds are needed to rank small reward differences across objective variants.
- **Retention and large-$k$ breadth:** Our retention suite covers canonical code, single-tool use, and exact formatting rather than general language or safety benchmarks. Likewise, `pass@1` and `pass@4` measure short-budget concentration; large-$k$ evaluation is needed to test support expansion.
- **Missing distillation baseline:** We compared off-policy trajectory SFT and sparse RL directly, without yet running step-wise on-policy distillation under matched token and compute budgets.

## Next experiments

1. **Common-grid competence-by-budget sweep:** Run SFT steps `0, 25, 50, 75, 100` under one identical 20-step RL protocol and fresh prompt stream to separate a smooth sample-efficiency curve from a sharp threshold.
2. **Matched supervision-occupancy comparison:** Compare presentation-only SFT, observation-conditioned off-policy SFT, step-wise on-policy distillation, sparse RL, and hybrid distillation + RL under matched token and rollout budgets, measuring state coverage, mixed-group rate, terminal reward, and retention.
3. **Large-$k$ support test:** Evaluate source and RL-trained checkpoints at large $k$ to check whether RL uncovers novel successful trajectories or mainly concentrates existing probability mass.
4. **Group-informativeness interventions:** Cross group size $K$ with prompt filtering or dynamic resampling and track reward gain per generated token.
5. **Higher-power objective factorial:** Hold source checkpoints, prompts, rollout budget, and effective gradient scale fixed across more seeds to separate the two normalization main effects and their interaction, treating response length as a secondary outcome.
6. **Harder multi-turn environments:** Extend tool chains and perturb returned tool observations, using hidden and metamorphic checks to confirm the policy genuinely reads tool outputs rather than memorizing templates.

Across all nine stages, "can this model learn from RL?" turned out to depend on four measurable properties together: whether valid trajectories sit in the policy's state-conditioned support, how often the rollout budget yields mixed groups, whether retention constraints hold across updates, and whether gains beat a matched no-learning control on held-out prompts.
