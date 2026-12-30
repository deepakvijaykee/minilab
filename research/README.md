# When Does Verifier-Guided RL Help a Small Tool-Using Model?

*A controlled study of reachability, retention, matched efficacy, and objective normalization on Qwen3-0.6B.*

## Summary

When verifier-guided reinforcement learning stalls on a small language model, the reward curve looks flat for reasons that call for very different remedies. An on-policy update can amplify a working trajectory only if three conditions hold simultaneously: the policy samples that trajectory at least occasionally, the environment exposes the intermediate state on which later actions depend, and the verifier separates successes from failures within the same batch. Supervision, distillation, and RL operate on different links in that chain. Supervision changes which states and trajectories the policy visits, RL reallocates probability mass among trajectories already inside that support, and replay keeps existing skills from degrading during the handoff.

We tested this decomposition end to end on Qwen3-0.6B solving an exact two-tool calculator task using Minilab's native import, LoRA, `structured_output` SFT, and `agentic_trajectory` RL stack. Out of the box, the imported model carried strong language and tool priors yet achieved zero strict two-tool successes, leaving group-relative RL with zero gradient. Format-only SFT exposed sparse reward contrast, after which online training reward rose while held-out reward fell (`-4.167` percentage points across three seeds). Static curricula fared no better—failing even on seen training prompts—because they displayed second tool calls without conditioning on the returned output of the first tool. Switching to observation-conditioned trajectories raised strict two-tool success by `+70.833` percentage points across three matched seeds, and biasing replay toward at-risk canonical skills held prior behavior inside a `-5`-point non-inferiority margin on an independent 576-record audit.

With both reachability and retention satisfied, verifier-guided RL delivered repeatable held-out gains. At the first checkpoint passing a predeclared selector (SFT step 50), a 20-step RL run beat matched learning-rate-zero controls in all five seeds by `+20.313` percentage points on average (95% CI `[+3.069, +37.556]`) with every monitored prior skill preserved. Under that 20-step rollout budget, even the weaker step-25 predecessor improved across all five seeds (`+6.250` pp, 95% CI `[+2.620, +9.880]`), showing that the apparent competence cutoff depended on the finite sampling budget. Finally, a 2x2 factorial across advantage standardization and token-loss normalization reproduced positive learning in all four arms and every seed, while moving completion length (`-5.30` tokens, 95% CI `[-10.235, -0.365]`) at identical `pass@4` without resolving a reward difference—separating response conciseness from problem-solving support.

## Framing the problem

In a multi-turn tool environment, the prompt $x$, the policy $\pi_\theta$, and the tool executor jointly generate every rollout: the policy emits a tool call, the environment returns an observation, and the next call must condition on that returned value. A terminal verifier inspects only the completed episode. Three distinct failure modes can all present as "RL does not work":

- **Missing support:** the policy never samples a complete, protocol-valid trajectory.
- **Insufficient rollout contrast:** valid trajectories exist in support, yet a finite rollout budget rarely captures both a success and a failure on the same prompt.
- **Unmonitored forgetting:** gradient updates raise target accuracy while silently erasing skills the starting checkpoint already solved reliably.

Confusing these regimes wastes compute. Extra RL steps cannot invent a state-conditioned second tool call the policy never visits, larger static datasets fail when examples omit the intermediate tool observation, and a rising target curve hides regressions unless retention is audited independently.

We therefore organized the study around six sequential gates, moving forward only after diagnosing which regime controlled the previous result:

| Stage | Causal question | Observable | Remedy on failure |
|---|---|---|---|
| Execution | Do the environment, verifier, and estimator run as coded? | deterministic tasks, verifier checks, nonzero gradients, logit parity | fix implementation |
| Support | Can the policy sample the complete target trajectory? | strict reward and `pass@4` | revise supervision or base model |
| On-policy contrast | Do sampled groups disagree in reward? | mixed-group rate | change checkpoint, group size, or rollout budget |
| Retention | Do prior skills survive supervision and RL? | frozen precision and capability suite | rebalance replay weights |
| Efficacy | Does gradient learning beat continuation noise out of sample? | learned minus matched `lr=0` control | revise update or reject continuation |
| Mechanism | Which objective factor drives the observed shift? | controlled 2x2 factorial contrasts | run factorized comparison |

![Decision map for the complete experimental sequence](figures/study_decision_map.png)

*Figure 1. Decision record across all twelve stages and five scientific gates (`Reward varies`, `Target reachable`, `Prior skills preserved`, `RL > matched control`, `Objective factor isolated`). Green marks a passed predeclared gate, red marks a failed gate, yellow marks an inconclusive interval or diagnostic-only run, and grey dashes mark downstream gates intentionally not tested. Infrastructure sanity runs establish execution only and are kept separate from learning evidence.*

## Experimental setup

### Model, adaptation, and compute

- **Base policy:** Qwen3-0.6B (`596,623,360` parameters) imported natively into Minilab via `scripts/import_hf.py`. On the fp32 parity probe, native and Hugging Face logits matched to `4.48e-05` max absolute error and `4.02e-06` mean absolute error.
- **Adaptation:** native query/value LoRA (`rank=4`, `alpha=8`) for all adapted runs, leaving base weights frozen.
- **Supervised handoff:** the final canonical-biased replay curriculum (`--dataset structured_output --structured-curriculum canonical_replay`) ran for 100 optimizer steps at batch size 1 with 4-step gradient accumulation and learning rate `2e-5`. Throughout the competence map, one "SFT step" denotes one optimizer step along this fixed curriculum.
- **RL rollouts:** group size $K=4$ completions per prompt. Two-tool episodes used `agentic_trajectory` three-stage rollouts (first call, second call after the first observation, and final answer) with separate action credit, at most 64 generated tokens per stage, and learning rate `1e-5` on learned arms.
- **Hardware:** one NVIDIA L4 GPU.

### The exact two-tool calculator task

Each prompt asks for a composition of two additions. A valid episode follows this causal chain:

```text
user:      Add 7 and 5, then add 3 to that result.
assistant: {"tool":"add","arguments":{"a":7,"b":5}}
tool:      12
assistant: {"tool":"add","arguments":{"a":12,"b":3}}
tool:      15
assistant: <answer>15</answer>
```

The verifier assigns terminal reward 1 only when all six conditions hold simultaneously:

- both assistant turns emit valid JSON inside the expected tool-call envelope;
- both calls select the requested tool;
- the first call uses the two source operands from the user prompt;
- the second call uses the returned intermediate observation together with the final operand;
- both environment observations match the executed calls;
- the final turn emits the exact `<answer>...</answer>` envelope matching the second observation.

Any violation returns reward 0. Intermediate metrics (JSON validity, tool selection, argument match, observation match, answer format, and grounding) were logged strictly for diagnosis while the binary endpoint remained the sole optimization reward.

### Mixed groups and advantage algebra

For a prompt with $K$ sampled rewards $r_1,\ldots,r_K$, the centered and standardized group advantages are

```math
A_i^{\mathrm{centered}} = r_i - \bar r,
\qquad
\bar r = \frac{1}{K}\sum_{j=1}^{K} r_j,
```

```math
A_i^{\mathrm{standardized}} =
\frac{r_i-\bar r}{s_r + \epsilon}.
```

Whenever all $K$ rollouts fail—or all $K$ succeed—every centered advantage is identically zero. A **mixed group** contains at least one reward-1 and at least one reward-0 completion. Under a binary verifier, mixed-group rate measures directly how often a batch carries any group-relative task gradient. Positive mixed-group rate is necessary for signal without guaranteeing generalization: finite sampling can still miss rare successes, and updates can overfit a narrow prompt stream or erode prior skills.

At fixed group size $K=4$, the leave-one-out REINFORCE baseline reduces to an exact scalar multiple of the centered advantage:

```math
A_i^{\mathrm{LOO}}
= r_i - \frac{1}{K-1}\sum_{j\ne i}r_j
= \frac{K}{K-1}(r_i-\bar r)
= \frac{4}{3}A_i^{\mathrm{centered}}.
```

Because an uncompensated RLOO arm would mainly change effective step size by $4/3$, we treated it algebraically instead of spending an experimental corner on a rescaled duplicate.

### Counterfactual controls and metrics

Every efficacy test paired each learned branch with a **no-learning control**: identical starting checkpoint, training seed, prompt stream, decoding parameters, step count, save/reload path, and held-out evaluation protocol, with learning rate set to zero. Our primary estimand is the paired seed-level difference in held-out strict reward:

```math
\Delta_s = \hat R_{s,\mathrm{learned}} - \hat R_{s,\mathrm{control}}.
```

Using a matched `lr=0` continuation removes sampling drift, reload effects, and evaluation jitter that raw pre/post comparisons conflate with learning. Paired seed effects are summarized with two-sided 95% Student-$t$ intervals (descriptive uncertainty ranges for $n=3$ or $n=5$ seeds). Retention non-inferiority bounds in Section 6 are computed over the much larger record-level audit (576 paired outcomes), which gives tighter precision than a three-seed summary.

Three-seed studies used training seeds `17, 42, 73`; five-seed competence and objective studies added `101, 137`. Evaluation seeds and prompt blocks stayed strictly separate from training and were retired after each study so later stages never reused earlier prompts.

We monitored six quantities across stages:

- **Strict reward / `pass@1`:** mean binary terminal reward across sampled trajectories.
- **`pass@4`:** fraction of prompts with at least one valid trajectory in 4 samples.
- **Mixed-group rate:** fraction of 4-sample groups containing both 0 and 1 rewards.
- **Online vs. held-out reward:** reward observed on the training rollout stream versus untouched evaluation prompts.
- **Retention:** canonical code repair, single-tool calculator behavior, and exact answer formatting, backed by a 576-record frozen audit with a `-5` percentage-point non-inferiority margin.
- **Diagnostics:** completion length, per-stage success, advantage statistics, clip fraction, entropy, KL, gradient norm, and GPU memory.

## Experimental progression

### 1. Separating infrastructure execution from missing learning signal

Before changing any model or curriculum, we verified that zero-reward runs reflected the policy's output distribution rather than broken trainer or verifier code.

Initial systems checks validated deterministic task generation, hidden and metamorphic verifier tests, native checkpoint conversion, LoRA parameter ownership, multi-turn action attribution, checkpoint metadata guards, and end-to-end L4 execution. A local `7.37M`-parameter sanity-check policy completed two separate 10-step CUDA runs cleanly, yet every completion degenerated into repeated `s` tokens. Rewards, reward variance, and advantages stayed identically zero: the estimator executed cleanly while its task component vanished.

Imported SmolLM2-135M and Qwen3-0.6B produced coherent code and tool-like text, yet strict terminal reward remained zero for both. We dropped SmolLM2-135M and retained Qwen3-0.6B because single-tool diagnostics showed meaningful partial tool competence (intermediate stage scores from `0.25` to `0.75`) failing mainly on malformed closing envelopes. With zero terminal variance, we halted the planned RL launch before spending compute on zero gradients.

### 2. Format supervision moves valid completions into support

Partial tool scores pointed to protocol closure as the immediate bottleneck: nearly correct trajectories still received zero whenever the final envelope missed a closing tag or JSON field. To test whether format supervision alone could expose reward contrast, we ran 50 steps of `structured_output` SFT covering raw Python, tool calls, and `<answer>` envelopes. After correcting EOS handling in the evaluator, the pre-RL probe measured:

| Diagnostic | Result |
|---|---:|
| Strict single-tool terminal success | 15/16 = 93.75% |
| Exact answer format | 16/16 = 100% |
| Mixed four-sample groups | 25% |
| Code syntax | 4/4 |
| Code semantics (after visible-test correction) | 3/4 |

Mixed groups were now non-zero, passing the support gate. A single-seed 10-step RL continuation stayed flat (`93.75%` to `93.75%`), confirming end-to-end execution while leaving policy efficacy unresolved without a matched control.

![Reward signal formation and the online/held-out mismatch](figures/signal_and_evaluation.png)

*Figure 2. (A) Strict terminal success and mixed-group rates across the `Tiny 7M policy`, `Imported Qwen3-0.6B`, and `After exact-envelope SFT`; format supervision moved both above zero. (B) On the subsequent three-seed harder-suite test, every seed gained online training reward over its `lr=0` control (`+12.5%`, `+10.0%`, `+5.0%`) while losing held-out strict reward (`-3.125%`, `-3.125%`, `-6.25%`). Grey lines connect the two measurements for each seed.*

### 3. Matched controls reverse the online-reward signal

Moving to a harder evaluation suite, we compared SFT-only, learned RL, and matched `lr=0` controls across three seeds:

| Seed | SFT-only | Learned RL | No-learning control | Learned - control |
|---:|---:|---:|---:|---:|
| 17 | 59.375% | 56.250% | 59.375% | -3.125 pp |
| 42 | 65.625% | 62.500% | 65.625% | -3.125 pp |
| 73 | 68.750% | 62.500% | 68.750% | -6.250 pp |
| **Mean effect** |  |  |  | **-4.167 pp** |

Every seed regressed out of sample (mean `-4.167 pp`, paired 95% CI `[-8.65, +0.32]`). On the online training stream, however, learned minus control was positive in all three seeds (`+12.5`, `+10.0`, and `+5.0` points).

The matched control prevented a costly mistake. Reading the online training curve alone would have mistaken overfitting to a narrow rollout stream for real progress and pushed us toward longer RL runs. Instead, the negative held-out shift pointed back upstream to how the source checkpoint was supervised.

### 4. Static curricula omit the intermediate environment state

Three follow-up SFT interventions tested whether wider task variety or heavier weighting on static two-tool examples could unlock chained calculator calls:

| Intervention | Three-seed outcome | Decision |
|---|---|---|
| Broad hard-task curriculum (12 training code families) | Held-out challenge code rose from `12.5%` to `25.0%` in every seed (below the declared 25-point gain); chained reward stayed `0%` | Do not launch RL |
| Chain-weighted presentation SFT vs. matched basic SFT | Exact second-call arguments stayed `0%` in every seed; some canonical checks regressed | Reject curriculum |
| Seen / adjacent / fixed prompt diagnostic | Exact arguments stayed `0%` on sampled training rows, neighboring rows, and a fixed set in every seed | Replace supervision unit |

Scoring `0%` on *seen training rows* ruled out a held-out generalization story. Presentation-only demonstrations showed text resembling a second tool call without reproducing the causal state in which that call must be chosen—namely, **after observing the returned output of the first tool**. Adding more static examples could not repair a missing conditional transition.

### 5. Observation-conditioned trajectories unlock reachability

We changed the supervised unit from presentation-only text to full two-tool trajectories containing both tool observations, holding the rest of the SFT recipe matched:

| Seed | Presentation-only SFT | Observation-conditioned SFT | Gain |
|---:|---:|---:|---:|
| 17 | 9.375% | 68.750% | +59.375 pp |
| 42 | 6.250% | 78.125% | +71.875 pp |
| 73 | 3.125% | 84.375% | +81.250 pp |
| **Mean** | **6.250%** | **77.083%** | **+70.833 pp** |

First- and second-call intermediate accuracies climbed in lockstep with terminal reward, confirming that conditioning on the returned tool output supplied the missing state. Yet canonical code repair, single-tool calculator calls, and exact formatting regressed in every seed. Reachability was solved; retention had broken.

### 6. Canonical-biased replay satisfies retention

An equal-family replay mixture kept two-tool reward high (`78.125%`, `71.875%`, and `78.125%`) and cleared small diagnostic checks, yet failed the larger frozen precision audit (96 outcomes per checkpoint and seed; 576 paired evaluations total):

- Seed-level canonical effects: `-10.417`, `-2.083`, and `+1.042` points (mean `-3.819`).
- One-sided 95% lower bound: `-7.787` points, falling below the `-5`-point non-inferiority margin.

A small preservation suite would have promoted that checkpoint family by mistake. Because forgetting proved asymmetric across skills, we shifted replay mass directly toward the canonical behaviors at risk. The revised 1,200-record `canonical_replay` dataset paired 400 raw examples and 500 canonical examples (250 tool and 250 answer) with 300 two-tool stages (100 per trajectory stage). After 100 optimizer steps:

| Seed | Matched basic SFT | Canonical-biased replay | Gain |
|---:|---:|---:|---:|
| 17 | 9.375% | 65.625% | +56.250 pp |
| 42 | 6.250% | 81.250% | +75.000 pp |
| 73 | 3.125% | 78.125% | +75.000 pp |
| **Mean** | **6.250%** | **75.000%** | **+68.750 pp** |

On the same 576-record independent audit:

- Seed-level canonical effects: `-3.125`, `-1.042`, and `0` points (mean `-1.389`).
- One-sided 95% lower bound: `-3.353` points, safely above the `-5`-point margin.
- Every candidate reward and answer-format floor passed.

These checkpoints were the first family eligible for RL.

![Trajectory reachability and replay preservation](figures/curriculum_handoff.png)

*Figure 3. (A) Paired three-seed strict two-tool success jumping from `Presentation-only SFT` (`3.125%–9.375%`) to `Observation-conditioned SFT` (`68.75%–84.375%`). (B) Independent 576-record canonical precision audit: dots show seed effects, diamonds show means, and downward whiskers show the one-sided 95% lower bound against the `-5 pp margin` dashed line. `Equal-family replay` crossed the margin (`-7.79%`), while `Canonical-biased replay` stayed above it (`-3.35%`).*

### 7. First paired RL run motivates higher resolution

The accepted `canonical_replay` checkpoints entered a three-seed, 10-step matched RL test (16 training prompts x 4 generations; evaluated on 8 untouched prompts x 4 generations). Learned minus control effects were `0`, `+6.25`, and `+9.375` points—mean `+5.208` points, paired 95% CI `[-6.65, +17.07]`. Two of three seeds were positive and every retention check passed.

That wide interval left three hypotheses alive: a genuine gain masked by small-sample seed variance, an update too brief to separate from zero, or an unstable local improvement. Simply extending those same arms on the same prompts would have confounded longer training with stream adaptation. We instead designed a cleaner measurement: a five-seed competence map across fresh prompts with a predeclared selector.

### 8. Competence map and five-seed 20-step RL efficacy

Five independent `canonical_replay` SFT trajectories were probed at optimizer steps `0, 25, 50, 75, 100`. Before inspecting outcomes, a checkpoint passed the frozen selector only if it met all four thresholds:

- mean held-out mixed-group rate `>= 20%` (8 prompts x 4 samples per seed);
- mean short-probe mixed-group rate `>= 20%` (5 `lr=0` steps over 16 prompts);
- at least 4 of 5 seeds observing a mixed group during the short probe;
- mean held-out `pass@4 >= 25%`.

| SFT step | Strict reward | `pass@4` | Held-out mixed groups | Short-probe mixed groups | Selector |
|---:|---:|---:|---:|---:|---|
| 0 | 0.000% | 0.0% | 0.0% | 0.0% | Fail |
| 25 | 1.875% | 7.5% | 7.5% | 0.0% | Fail |
| 50 | 36.875% | 82.5% | 80.0% | 88.0% | First pass |
| 75 | 68.125% | 97.5% | 85.0% | 80.0% | Pass |
| 100 | 68.750% | 97.5% | 80.0% | 76.0% | Pass |

We then ran a fresh 20-step matched RL block (16 prompts x 4 samples per arm and seed) starting from both step 50 and its step-25 predecessor:

| Source checkpoint | Seed effects (learned - control) | Mean effect | Paired 95% CI | Retention |
|---|---|---:|---:|---|
| SFT step 25 | +6.25, +4.6875, +10.9375, +3.125, +6.25 pp | +6.250 pp | [+2.620, +9.880] | 1 seed regressed single-tool check |
| SFT step 50 | +14.0625, +28.125, +6.25, +40.625, +12.5 pp | +20.313 pp | [+3.069, +37.556] | All 5 seeds preserved |

Both levels improved over their matched `lr=0` controls in every seed, with a step-50 minus step-25 difference-in-differences of `+14.063` points (95% CI `[-6.424, +34.549]`). Step 25's result revised our interpretation of the selector: although a 5-step probe saw zero mixed groups at step 25, 20 steps of rollouts sampled enough rare wins for every seed to learn—though one seed lost single-tool retention. Step 50 remained the first operating point combining strong held-out gains with full retention across all five seeds.

![Competence map and matched RL efficacy](figures/competence_and_efficacy.png)

*Figure 4. (A) Five-seed competence map showing `pass@4`, `held-out mixed groups`, and `short-probe mixed groups` across SFT steps `0–100`; the vertical dashed line marks step 50 (`first level passing the frozen selector`). (B) Earlier three-seed, 10-step matched estimate (`mean +5.21 pp`, `95% CI [-6.65, +17.07]`). (C) Fresh five-seed, 20-step comparison: both `Step 25` (`+6.25 pp`, one seed regressed) and `Step 50` (`+20.31 pp`, all seeds preserved) improved over matched controls in every seed. Points are seed effects; diamonds and bars mark means and two-sided 95% Student-$t$ intervals.*

### 9. Factorizing advantage scaling and token-loss normalization

Once efficacy replicated at step 50, we tested which part of the RL objective drove the gain. On a fresh five-seed, 20-step block using the same step-50 checkpoints and matched `lr=0` controls, we ran a 2x2 factorial (`--agentic-advantage-estimator` x `--agentic-loss-normalizer`) crossing:

1. standardized versus centered group advantages;
2. token loss normalized by realized response length versus a fixed generation budget.

All four arms beat their matched controls in all five seeds and passed every retention check:

| Advantage | Token-loss normalization | Mean reward effect | Paired 95% CI | Positive seeds |
|---|---|---:|---:|---:|
| Standardized | Response mean | +17.188 pp | [+9.071, +25.304] | 5/5 |
| Centered | Response mean | +17.500 pp | [+7.665, +27.335] | 5/5 |
| Standardized | Fixed generation budget | +21.875 pp | [+12.272, +31.478] | 5/5 |
| Centered | Fixed generation budget | +22.188 pp | [+15.411, +28.964] | 5/5 |

The predeclared corner contrast—centered + fixed budget minus standardized + response mean—yielded seed-level reward differences of `+9.375`, `0`, `+4.6875`, `0`, and `+10.9375` points (mean `+5.00` pp, 95% CI `[-1.346, +11.346]`). No reward contrast excluded zero, so the factorial confirmed robustness of the RL gain across all four variants without ranking them by reward.

Completion length moved cleanly across all five seeds. Under the exact same primary contrast, centered + fixed budget shortened responses by `4.83`, `4.55`, `1.56`, `12.03`, and `3.53` tokens (mean `-5.30` tokens, 95% CI `[-10.235, -0.365]`), while `pass@4` was identical between the two corners in every seed. Dropping both normalizers altered response conciseness without changing how many prompts the policy could solve.

![Objective-factorization results](figures/objective_factorization.png)

*Figure 5. (A) All four 2x2 objective variants improved held-out reward over matched `lr=0` controls across all five seeds. (B) The predeclared corner contrast (centered + fixed budget minus standardized + response mean) stayed inconclusive on reward (`+5.00 pp`, 95% CI crossing `0.0%`). (C) The same contrast shortened completions in all five seeds (`-5.30` tokens, 95% CI strictly below `0`). Points are paired seed effects; diamonds and bars mark means and two-sided 95% Student-$t$ intervals.*

## Mechanistic synthesis

Putting the nine experiments together yields five clean mathematical principles that explain both the failures and the wins.

### Supervision shapes occupancy; RL reallocates mass within it

The task-directed component of an on-policy gradient is

```math
g(\theta) =
\mathbb{E}_{x,\tau\sim\pi_\theta}
\left[A(x,\tau)\nabla_\theta\log\pi_\theta(\tau\mid x)\right].
```

The verifier supplies $A(x,\tau)$, while the current policy $\pi_\theta$ determines which trajectories ever enter the expectation. When Qwen3-0.6B sampled zero valid two-tool episodes, centered advantages vanished. Observation-conditioned SFT shifted $\pi_\theta(\tau\mid x)$ so valid trajectories entered the rollout distribution, giving RL nonzero contrast to concentrate probability mass onto working behavior. Large pretrained models can sometimes start inside that informative band—enabling RL without preliminary SFT—whereas a 0.6B model on an exact multi-turn protocol began outside it.

### Multi-turn reachability depends on state-conditioned transitions

A two-tool rollout factorizes across policy actions and environment transitions:

```math
\pi(a_1\mid x)\;P(o_1\mid x,a_1)\;
\pi(a_2\mid x,a_1,o_1)\;P(o_2\mid \cdots)\;
\pi(a_3\mid x,a_1,o_1,a_2,o_2).
```

Presentation-only data showed tokens resembling $a_2$ without conditioning on $(x, a_1, o_1)$, causing failure even on seen training rows. Training on actual trajectories directly supervised $\pi(a_2\mid x, a_1, o_1)$, accounting for the `+70.833`-point jump. In general agentic settings, early actions shift every downstream observation distribution, so flattened or final-answer-only demonstrations routinely leave policies calibrated to teacher text while failing under live environment states.

### Competence, group size, and rollout budget interact jointly

Let $p_x$ denote the policy's strict success probability on prompt $x$. With binary rewards and group size $K$, a group is mixed with probability

```math
q_K(p_x) = 1 - p_x^K - (1 - p_x)^K.
```

Across a rollout budget of $B$ prompt groups, the expected number of informative groups is $B\,\mathbb{E}_x[q_K(p_x)]$. Three levers control that quantity simultaneously:

- supervision or distillation shifts $p_x$;
- group size $K$ raises $q_K(p_x)$ at fixed $p_x$;
- total rollout budget $B$ governs how often rare mixed groups are encountered.

Step 25 illustrates that coupling directly: 5 probe steps observed zero mixed groups, yet 20 training steps encountered enough rare wins for all five seeds to gain `+6.250 pp` on average. What looks like a sharp checkpoint threshold under a tiny probe is really an operating point in the joint space of $(p_x, K, B)$.

### Replay acts as a behavioral constraint

The supervised handoff solves a constrained optimization problem:

```math
\max_\theta R_{\text{two-tool}}(\theta)
\quad\text{subject to}\quad
R_j(\theta) \ge R_j(\theta_0) - \delta_j
\quad\text{for each retained skill }j.
```

Trajectory-only SFT maximized the target while violating the retention constraints in every seed, and equal-family replay failed the `-5`-point audit margin because empirical forgetting was uneven across tasks. Canonical-biased replay placed extra weight on the active constraints, preserving prior skills while keeping the two-tool gain (`+68.750 pp`).

### Matched controls, objective weighting, and the feedback spectrum

Section 3's reversal (`+12.5, +10.0, +5.0` online vs. `-4.167 pp` held-out) shows why online training reward measures rollout-stream adaptation rather than out-of-sample policy improvement; pairing learned updates against `lr=0` continuations on identical streams isolates genuine learning. Similarly, Section 9 shows how estimator normalizers reweight gradients even at fixed reward: dividing by within-group standard deviation upweights low-variance prompts, and dividing by realized response length alters per-token scale as completions grow or shrink. All four arms learned robustly, while removing both normalizers cut response length by `5.30` tokens at identical `pass@4`.

Looking ahead, our findings position off-policy SFT, on-policy distillation, and sparse RL along one spectrum of state coverage and feedback density:

- **Off-policy trajectory SFT** installs missing behaviors efficiently once demonstrations cover the real environment transitions.
- **On-policy distillation** supplies dense teacher feedback directly on student-generated states, shrinking train-inference mismatch even when terminal successes remain rare.
- **Verifier-guided RL** optimizes terminal correctness directly without constraining reasoning style to a teacher's wording once mixed groups appear.
- **Hybrid pipelines** can pair dense teacher guidance for early state coverage with sparse terminal RL once valid trajectories are reachable.

## Connection to prior literature

Framing SFT and RL through policy occupancy reconciles the apparent split between cold-start pipelines and RL-zero results. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) demonstrates that a sufficiently capable base model can expose working reasoning paths under large-scale RL without prior SFT, while the full R1 recipe still combines cold-start supervision with staged training. Our competence map captures the same dependency at 0.6B scale: supervision earns its place by shifting valid trajectories into the rollout budget.

[Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) emphasizes base-policy competence and identifies a response-length bias induced by GRPO's per-group dispersion and response-length normalizers. Our 2x2 factorial separates those effects empirically: every arm beat its matched `lr=0` control on held-out reward, while removing both normalizers shortened completions at unchanged `pass@4` even while reward differences remained unresolved.

[Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?](https://arxiv.org/abs/2504.13837) uses large-$k$ evaluation to ask whether RL discovers new reasoning modes or concentrates probability onto modes the base policy already visits. Our experiments establish higher `pass@1` under $K=4$, which measures probability concentration rather than support expansion; large-$k$ sampling is the direct follow-up.

On multi-turn state coverage, [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) trains on student rollouts to close the train-inference gap, [Step-wise On-policy Distillation for Small Language Model Agents](https://arxiv.org/abs/2605.07725) shows how an early tool error shifts subsequent observations off distribution, and [Self-Supervised On-Policy Distillation](https://arxiv.org/abs/2605.17497) turns correct-vs-wrong contrasts inside a mixed group into dense state-local supervision.

Finally, [REINFORCE leave-one-out](https://arxiv.org/abs/2402.14740) and the [group-standard-deviation identity](https://arxiv.org/abs/2607.00152) ground our factorial arms: at $K=4$, RLOO rescales centered advantages by a constant $4/3$, whereas standard-deviation normalization changes the relative weight of prompts based on sampled reward variance.

## Systems corrections that changed what we measured

Two engineering fixes directly altered the measurement rather than just throughput:

1. **Streaming backward across rollout stages:** Retaining all 12 computation graphs simultaneously overflowed the L4's `21.62 GB` VRAM. Streaming backward released each stage graph immediately after accumulating its gradient into the same optimizer step, lowering peak memory to `4.49 GB` on the sanity run and `4.74-4.78 GB` on final runs while preserving exact gradient equivalence.
2. **Evaluator and control invariants:** Fixing EOS termination before reporting structured-output accuracy, applying the intended visible tests for code semantics, and introducing matched `lr=0` controls once pre/post checks proved ambiguous all changed what outcomes were valid to report.

In small-scale RL studies, memory layout, resume fidelity, and evaluator rules are part of the estimator itself.

## Scope and limitations

- **Narrow transfer axes:** All results rest on one 0.6B instruction model, Q/V LoRA, a two-step calculator grammar, and binary terminal reward. Larger scales, full-parameter updates, deeper tool horizons, heterogeneous tools, and graded rewards remain open.
- **Small-sample resolution:** Paired 3- and 5-seed intervals expose seed variability honestly, yet the early 10-step study and later 20-step studies changed checkpoint, prompt block, seed count, and budget together. A single common grid is needed to estimate the competence-by-budget interaction cleanly, and higher seed counts are needed to rank small reward gaps between objective variants.
- **Retention and large-$k$ breadth:** Our retention suite tests canonical code repair, single-tool calculator calls, and exact formatting rather than general language or safety benchmarks. Likewise, `pass@1` and `pass@4` measure short-budget concentration; large-$k$ evaluation is needed to test support expansion.
- **Missing on-policy distillation arm:** We compared off-policy trajectory SFT and sparse RL directly; adding step-wise on-policy distillation under matched token and compute budgets will test whether dense student-state supervision reaches the informative band faster and whether terminal RL still adds value afterward.

## Next experiments

1. **Common-grid competence-by-budget sweep:** Run SFT steps `0, 25, 50, 75, 100` under one identical 20-step RL protocol and fresh prompt stream to distinguish a smooth sample-efficiency curve from a sharp regime shift.
2. **Matched supervision-occupancy comparison:** Compare presentation-only SFT, observation-conditioned off-policy SFT, step-wise on-policy distillation, sparse RL, and hybrid distillation + RL under matched token and rollout budgets, tracking state coverage, mixed-group rate, terminal reward, and retention.
3. **Large-$k$ support evaluation:** Sample source and RL-trained policies at large $k$ to check whether RL uncovers novel successful trajectories or concentrates existing probability mass.
4. **Group-informativeness interventions:** Cross group size $K$ with prompt filtering or dynamic resampling, measuring zero-variance group rate and reward gain per generated token.
5. **Higher-power objective factorial:** Fix source checkpoints, prompt streams, rollout budget, and effective gradient scale across more seeds to separate the two normalization main effects and their interaction, tracking completion length as a mediated behavioral outcome.
6. **Deeper multi-turn environments:** Extend tool chains and perturb returned tool observations, using hidden and metamorphic checks to verify the policy genuinely conditions on returned state.

Taken together, the study shows that whether a small model learns from RL is determined jointly by four measurable quantities: whether valid trajectories lie inside its state-conditioned support, how often the rollout budget produces mixed groups, whether retention constraints hold across updates, and whether held-out gains clear a matched no-learning control.
