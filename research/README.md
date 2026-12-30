# When Does RLVR Help a Small Tool-Using Model?

*A controlled study on Qwen3-0.6B examining cold-start SFT, catastrophic forgetting, rollout budgets, and GRPO vs. Dr. GRPO normalization.*

When reinforcement learning with verifiable rewards (RLVR) stalls on a small language model, a flat reward curve rarely explains why. The model may never sample a working solution, leaving every prompt group with zero variance and zero gradient. In multi-turn tool use, it may never have practiced acting after reading a live tool output. Even when training reward climbs, the policy can overfit a small prompt stream while losing held-out accuracy, or forget earlier skills during cold-start SFT. Treating all of these as "RL does not work" leads to the wrong fix.

We separated those failure modes through a controlled sequence of experiments on Qwen3-0.6B solving a two-step calculator task in Minilab. Out of the box, the imported model wrote coherent tool-like text yet scored `0.0%` exact-match accuracy on single-tool prompts, leaving group-relative RL with zero gradient. Brief format SFT created nonzero reward variance on single-tool prompts. On a harder evaluation suite, however, online training reward beat a matched `lr=0` control by `+5.0` to `+12.5` points while held-out accuracy fell by `-4.2` points on average across three seeds. Static single-turn SFT then failed completely on chained tool calls, even on training prompts the model had just seen.

Two upstream changes broke that stalemate. Switching cold-start SFT to full multi-turn trajectories containing live tool outputs jumped two-tool accuracy by `+70.8` points. Weighting replay toward earlier skills kept forgetting within a `5`-point tolerance on a held-out retention check. With both fixes in place, 20 steps of RLVR beat matched `lr=0` controls in all five seeds by `+20.3` points on average with zero forgetting on tracked tasks.

Two follow-up studies clarified what drove those gains. First, a weaker starting checkpoint (SFT step 25) that showed zero mixed groups on a short probe still improved in all five seeds under the 20-step budget (`+6.3` points on average, though one seed regressed on single-tool calls), showing that the apparent starting threshold moves with the rollout budget. Second, crossing GRPO and Dr. GRPO advantage scaling against response-length and fixed-budget loss normalization produced positive learning in every seed for all four variants. Dropping both GRPO normalizers shortened held-out completions by `5.3` tokens at identical `pass@4` without clearly separating accuracy.

## Setup: task, model, and RLVR notation

Our main task is a two-step calculator problem. Each prompt asks the model to add two integers with a calculator tool, read the returned number, call the calculator a second time to add a third integer, and report the final total inside `<answer>` tags. A complete trajectory alternates three assistant turns with two tool observations, and each assistant turn conditions on the history built so far:

```math
\begin{aligned}
\tau &= (x, a_1, o_1, a_2, o_2, a_3), \\[4pt]
c_1 &= x, \qquad c_2 = (x, a_1, o_1), \qquad c_3 = (x, a_1, o_1, a_2, o_2).
\end{aligned}
```

Omitting the full formatting instructions in the prompt, a passing episode looks like this:

```text
user (x):        Use the calculator twice to compute (7 + 5) + 3...
assistant (a_1): <tool_call>{"tool":"add","arguments":{"a":7,"b":5}}</tool_call>
tool (o_1):      <tool_result>12</tool_result> ...
assistant (a_2): <tool_call>{"tool":"add","arguments":{"a":12,"b":3}}</tool_call>
tool (o_2):      <tool_result>15</tool_result> ...
assistant (a_3): <answer>15</answer>
```

The verifier assigns binary episode reward `1` only when six exact-match checks pass together: both tool-call turns emit valid JSON inside `<tool_call>...</tool_call>`, both invoke `add`, the first call uses the two source integers from the prompt, the second call uses the returned first observation and the third integer, both executed calls match their outputs, and the final turn emits `<answer>...</answer>` equal to the second tool output. Any error scores `0`.

Our multi-turn RLVR trainer runs single-epoch, unclipped, reference-free policy-gradient updates with KL coefficient $\beta = 0$ and equal `1/3` weight across the three assistant turns. Each turn receives its own binary exact-match reward: exact first-call execution for turn 1, exact second-call execution for turn 2, and full episode success for turn 3. Finer diagnostics—JSON validity, tool name, argument schema, answer-tag format, and agreement with the second tool output—are logged for inspection and never used as shaped rewards.

Two other task sets appear throughout the study. To catch catastrophic forgetting, we track three earlier skills the initial SFT model already handles well: raw Python code repair (plain code without Markdown fences), single-tool calculator calls, and exact `<answer>` formatting. Early stages also test harder single-tool prompts involving signed integers, distractor numbers, error recovery, and single-turn chained arithmetic (computing an intermediate sum mentally before one tool call), alongside held-out Python repair tasks.

All RL runs process one prompt per optimizer step (batch size `1`) and sample a group of $G = 4$ trajectories per prompt. Given $G$ binary rewards $r_i$ (`0` or `1`, for $i = 1, \dots, G$) on a prompt, define the group mean and population standard deviation:

```math
\mu = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma = \sqrt{\frac{1}{G}\sum_{j=1}^{G} (r_j - \mu)^2}.
```

Dr. GRPO uses mean-centered advantages, whereas standard GRPO divides by $\sigma$ whenever rewards vary across the group and sets zero-variance groups to zero:

```math
A_i^{\mathrm{DrGRPO}} = r_i - \mu,
\qquad
A_i^{\mathrm{GRPO}} =
\begin{cases}
\dfrac{r_i - \mu}{\sigma}, & \sigma \gt 0, \\[6pt]
0, & \sigma = 0.
\end{cases}
```

Whenever all $G$ rollouts fail or all $G$ succeed, $\sigma$ is zero and every advantage vanishes. With binary rewards, a prompt carries a policy gradient only when its group is mixed, containing at least one `1` and at least one `0`. The fraction of mixed groups therefore measures how often a batch supplies learning signal, though nonzero gradients can still overfit a small prompt stream or erode earlier skills.

To separate genuine generalization from rollout overfitting or pipeline bugs, every RL run was paired with a matched `lr=0` control. The control shared the exact starting checkpoint, seed, prompt stream, sampling settings, step count, checkpoint save/reload path, and held-out evaluation, with learning rate set to zero. On the online training stream, it supplies the exact unchanged-policy baseline on the same rollouts. On held-out prompts, it rules out reload, RNG, or evaluation drift.

We report held-out accuracy gains over the matched `lr=0` control across three seeds (`17, 42, 73`) in early runs and five seeds (`17, 42, 73, 101, 137`) in the later checkpoint and normalization studies, summarized with two-sided 95% Student-$t$ confidence intervals. At three or five seeds, those intervals summarize small-sample seed variance rather than population guarantees. Training and evaluation seeds and prompts stayed strictly disjoint and were retired after each stage so later experiments never reused earlier prompts. Percentages in prose and tables are rounded to one decimal place from exact counts, so a reported mean or difference can differ by `0.1` points from subtracting rounded entries.

Our main experiments ran on Qwen3-0.6B (`596.6M` parameters) imported natively into Minilab and verified for fp32 logit agreement against Hugging Face (`4.5e-05` max and `4.0e-06` mean absolute error). Every fine-tuned run trained query/value LoRA adapters (`rank=4`, `alpha=8`) on frozen base weights with maximum generation length $L_{\max} = 64$ tokens per turn, using learning rate `1e-5` for RL on a single NVIDIA L4 GPU.

One memory fix made multi-turn RL fit on that GPU. Holding all `4 x 3 = 12` per-turn computation graphs simultaneously overflowed the L4's `21.6 GB` VRAM. Running backward one turn at a time freed each graph immediately after accumulating its scaled gradient into the same optimizer step. That kept gradients identical while lowering peak VRAM to `4.5 GB` on the sanity run and `4.7–4.8 GB` on final runs.

## False starts: zero variance, format SFT, and a misleading training curve

Before changing any model or dataset, we checked whether zero reward reflected a pipeline bug or a policy that never sampled valid outputs. Deterministic task generation, hidden test cases and input-perturbation verifier tests, native checkpoint import, LoRA wiring, multi-turn credit assignment, and resume checks all passed. A local `7.37M`-parameter model then ran two 10-step CUDA loops cleanly, yet every completion collapsed into repeated `s` tokens. Rewards, variance, and advantages stayed at zero: the trainer and verifier worked, while the policy never sampled a valid trajectory.

Imported SmolLM2-135M and Qwen3-0.6B produced readable Python and tool-like JSON, yet both still scored `0.0%` exact-match reward on single-tool prompts. We dropped SmolLM2-135M and kept Qwen3-0.6B because intermediate diagnostic checks showed real partial competence (component scores from `0.25` to `0.75`), failing mainly on malformed closing tags and JSON syntax. Because exact-match variance was zero, launching RL directly would have trained on zero gradients, so we moved upstream to cold-start SFT.

Those partial scores pointed to output formatting as the immediate bottleneck. Nearly correct calls scored zero whenever a closing tag or JSON field was slightly off. We ran 50 steps of single-turn format SFT covering raw Python repair, single-tool calls, and `<answer>` tags.

While checking that checkpoint, we caught and fixed two evaluation bugs before reporting numbers: enforcing EOS termination so raw Python solutions would not bleed into a second turn, and running the intended visible tests for code correctness. On the corrected check, single-tool accuracy rose to `93.8%` (`15/16`), exact `<answer>` formatting hit `100.0%` (`16/16`), mixed groups reached `25.0%`, code syntax hit `4/4`, and code correctness reached `3/4`. A single-seed 10-step RL run stayed flat at `93.8%`. The RL loop worked end to end, yet single-tool prompts were nearly saturated and needed a harder benchmark paired with a matched `lr=0` control.

Moving onto a harder held-out evaluation suite across three seeds brought our first surprise. On held-out prompts, SFT-only and the matched `lr=0` control matched exactly in every seed (`59.4%–68.8%`), while RL dropped in all three seeds:

| Seed | SFT-only | RL | `lr=0` control | RL - control |
|---:|---:|---:|---:|---:|
| 17 | 59.4% | 56.3% | 59.4% | -3.1 pp |
| 42 | 65.6% | 62.5% | 65.6% | -3.1 pp |
| 73 | 68.8% | 62.5% | 68.8% | -6.3 pp |
| **Mean** |  |  |  | **-4.2 pp** |

The paired 95% confidence interval was `[-8.6, +0.3]` points with no positive seed. On the online training rollouts, however, RL beat the `lr=0` control in every seed by `+12.5`, `+10.0`, and `+5.0` points.

![Reward signal formation and the online/held-out mismatch](figures/signal_and_evaluation.png)

*Figure 1. (A) Exact-match accuracy and mixed-group rate on single-tool prompts for the 7M model, imported Qwen3-0.6B, and Qwen3-0.6B after 50 steps of format SFT (labeled `After exact-envelope SFT`). (B) On the three-seed harder evaluation suite, RL beat the `lr=0` control on online training rollouts in every seed (`+12.5%`, `+10.0%`, `+5.0%`) while losing held-out accuracy in every seed (`-3.1%`, `-3.1%`, `-6.3%`, with two seeds coinciding at `-3.1%`). Grey lines connect the two measurements for each seed.*

Online training reward pointed in the opposite direction from held-out accuracy. Watching the training curve alone would have mistaken overfitting to a narrow prompt stream for progress and encouraged longer RL runs. Instead, the held-out drop pointed back upstream to what cold-start SFT was actually teaching.

## Multi-turn SFT needs live tool outputs, and triggers forgetting

We next tested whether broader or upweighted single-turn SFT could teach harder code repair and chained arithmetic before returning to RL. Three tests across three seeds all hit a wall:

| SFT change | Three-seed outcome | Decision |
|---|---|---|
| Broader hard-task SFT (12 Python families and harder single-tool prompts) | Held-out challenge code rose from `12.5%` to `25.0%` in every seed (below our 25-point target), while chained calculator accuracy stayed `0.0%` | Skip RL |
| Chain-weighted single-turn SFT vs. baseline SFT | Exact chained arguments stayed `0.0%` in every seed, and some earlier skills regressed | Reject dataset |
| Seen, neighboring, and fixed prompt check | Exact chained arguments stayed `0.0%` across all three splits in every seed | Change training format |

Scoring `0.0%` on seen training prompts ruled out ordinary overfitting or dataset size. In a two-tool episode, the trajectory distribution factorizes across assistant turns and environment transitions:

```math
P_\theta(\tau \mid x)
= \pi_\theta(a_1 \mid x)\, P(o_1 \mid x, a_1)\,
  \pi_\theta(a_2 \mid x, a_1, o_1)\, P(o_2 \mid x, a_1, o_1, a_2)\,
  \pi_\theta(a_3 \mid x, a_1, o_1, a_2, o_2).
```

The single-turn chained examples asked the model to compute an intermediate sum mentally and emit one tool call. They never showed the multi-turn history where the second call is chosen *after* executing the first tool and reading its returned output. Adding more single-turn examples could not teach a transition absent from the training data.

We switched both the task and the SFT data to full multi-turn trajectories containing both tool outputs, keeping the rest of the SFT recipe unchanged. Evaluated on the two-tool task across three seeds, the single-turn baseline rarely stumbled into a valid episode (`6.3%` mean), whereas multi-turn trajectory SFT jumped by `+70.8` percentage points:

| Seed | Single-turn SFT baseline | Multi-turn trajectory SFT | Gain |
|---:|---:|---:|---:|
| 17 | 9.4% | 68.8% | +59.4 pp |
| 42 | 6.3% | 78.1% | +71.9 pp |
| 73 | 3.1% | 84.4% | +81.3 pp |
| **Mean** | **6.3%** | **77.1%** | **+70.8 pp** |

First- and second-call accuracies climbed together with episode reward, confirming that conditioning on returned tool outputs supplied the missing context. Yet every seed lost accuracy on the three earlier skills: raw Python repair, single-tool calculator calls, and exact `<answer>` formatting.

Mixing the task families uniformly did not solve that forgetting. Uniform replay SFT (`1/3` raw Python, `1/3` single-tool calls and answers, `1/3` two-tool turns) kept two-tool accuracy high (`78.1%`, `71.9%`, and `78.1%`) and passed small spot checks, yet failed a larger held-out retention check.

That retention check evaluated `96` earlier-skill prompts per checkpoint and seed across paired candidate and baseline SFT runs (`576` total evaluations, or `288` paired outcomes pooled across the three seeds). Because we pooled all 288 paired outcomes rather than taking a three-seed $t$-interval over seed means, the test has enough power to detect small regressions against a one-sided 95% lower bound of `-5` points. Under uniform replay, seed-level shifts on earlier skills were `-10.4`, `-2.1`, and `+1.0` points (mean `-3.8` points), with a one-sided 95% lower bound of `-7.8` points. A small spot check would have promoted a forgetting checkpoint by mistake.

Because forgetting hit earlier skills unevenly, replay weights had to favor the fragile tasks instead of splitting data evenly by task name. Our weighted replay dataset (`1,200` examples) combined `400` raw Python examples and `500` single-tool examples (`250` tool calls and `250` final answers) with `300` two-tool turns (`100` per turn). We trained for `100` optimizer steps at batch size 1 with 4-step gradient accumulation and learning rate `2e-5`. Against the same single-turn SFT baseline (`6.3%` mean), it kept nearly all of the two-tool gain:

| Seed | Single-turn SFT baseline | Weighted replay SFT | Gain |
|---:|---:|---:|---:|
| 17 | 9.4% | 65.6% | +56.3 pp |
| 42 | 6.3% | 81.3% | +75.0 pp |
| 73 | 3.1% | 78.1% | +75.0 pp |
| **Mean** | **6.3%** | **75.0%** | **+68.8 pp** |

On the same 576-evaluation retention check, seed-level shifts shrank to `-3.1`, `-1.0`, and `0.0` points (mean `-1.4` points). The one-sided 95% lower bound rose to `-3.4` points, staying comfortably above the `-5`-point limit while passing every reward and formatting check.

![Trajectory reachability and replay preservation](figures/curriculum_handoff.png)

*Figure 2. (A) Paired three-seed two-tool accuracy comparing single-turn SFT (`3.1%–9.4%`, labeled `Presentation-only SFT`) against multi-turn trajectory SFT (`68.8%–84.4%`, labeled `Observation-conditioned SFT`). (B) Independent 576-evaluation retention check on earlier skills (`96` checks per checkpoint and seed vs. baseline SFT, labeled `control` on the y-axis). Dots mark seed shifts, diamonds mark means, and downward whiskers mark the pooled one-sided 95% lower bound against the `-5 pp` limit. Uniform replay (`Equal-family replay`) crossed the limit at `-7.8 pp`, while weighted replay (`Canonical-biased replay`) stayed above it at `-3.4 pp`.*

For the first time, we had a cold-start SFT checkpoint that solved multi-turn two-tool episodes and preserved earlier skills. We could now test RLVR cleanly.

## When RLVR works, and why the starting threshold moves with budget

Starting from those step-100 weighted-replay checkpoints (`75.0%` mean two-tool accuracy across three seeds), we ran an initial three-seed, 10-step RL pilot. Each step sampled 1 prompt from a 16-prompt training pool with 4 rollouts, and evaluation ran on 8 untouched prompts (`32` held-out rollouts per seed). RL minus `lr=0` held-out gains were `0.0`, `+6.3`, and `+9.4` points (mean `+5.2` points, paired 95% CI `[-6.6, +17.1]`), with every retention check passing.

Two of three seeds improved, yet the wide interval could not separate real improvement from seed noise, and step-100 checkpoints already sat near `75%` with limited headroom. Running more steps on the same prompt pool would have confounded longer training with overfitting.

We therefore expanded to five seeds (`17, 42, 73, 101, 137`) and fresh prompts, probing five independent weighted-replay SFT runs at optimizer steps `0, 25, 50, 75, 100`. Before running RL, we fixed four starting-checkpoint criteria: mean held-out mixed-group rate `>= 20%` (8 fresh prompts times 4 rollouts per seed, 40 groups total), mean short-probe mixed-group rate `>= 20%` across 5 `lr=0` steps over a 16-prompt pool (25 groups across five seeds), at least 4 of 5 seeds seeing a mixed group in that probe, and mean held-out `pass@4 >= 25%`.

| SFT step | `pass@1` | `pass@4` | Held-out mixed groups | Short-probe mixed groups | Check |
|---:|---:|---:|---:|---:|---|
| 0 | 0.0% | 0.0% | 0.0% | 0.0% | Fail |
| 25 | 1.9% | 7.5% | 7.5% | 0.0% | Fail |
| 50 | 36.9% | 82.5% | 80.0% | 88.0% | First pass |
| 75 | 68.1% | 97.5% | 85.0% | 80.0% | Pass |
| 100 | 68.8% | 97.5% | 80.0% | 76.0% | Pass |

Step 100 averages `68.8%` here rather than `75.0%` because this map evaluates five fresh SFT runs on a new 8-prompt held-out split. Step 50 was the first checkpoint to pass. Within four tries it already solved `82.5%` of prompts (`pass@4`), yielding mixed groups `80%–88%` of the time while its `36.9%` `pass@1` left wide headroom for RL.

We then ran a fresh 20-step RL block (16 training prompts and 16 fresh held-out prompts, `64` held-out rollouts per arm and seed) starting from both step 50 and step 25:

| Starting checkpoint | Per-seed gain (RL - `lr=0` control) | Mean gain | Paired 95% CI | Retention |
|---|---|---:|---:|---|
| SFT step 25 | `+6.3, +4.7, +10.9, +3.1, +6.3` pp | +6.3 pp | `[+2.6, +9.9]` | 1 of 5 seeds regressed single-tool check |
| SFT step 50 | `+14.1, +28.1, +6.3, +40.6, +12.5` pp | +20.3 pp | `[+3.1, +37.6]` | All 5 seeds preserved |

At step 50, RLVR beat its matched `lr=0` control in all five seeds by `+20.3` percentage points on average, with every tracked skill preserved. The gap between step 50 and step 25 averaged `+14.1` points (95% CI `[-6.4, +34.5]`).

Step 25 failed the 5-step probe with `0.0%` mixed groups, yet it still beat its `lr=0` control in all five seeds under 20 steps of training (`+6.3` points on average). Elementary probability explains why. Under a fixed policy that solves prompt $x$ with probability $p_x$, a group of $G$ independent binary rollouts has nonzero variance whenever the rollouts neither all succeed nor all fail. Across a rollout budget of $N$ prompt groups sampled from that fixed policy, the per-prompt mixed-group probability and expected count of informative groups are:

```math
\begin{aligned}
P(\text{mixed group} \mid x) &= 1 - p_x^G - (1 - p_x)^G, \\[6pt]
\mathbb{E}[\text{mixed groups}] &= N \, \mathbb{E}_x\!\left[1 - p_x^G - (1 - p_x)^G\right].
\end{aligned}
```

Cold-start SFT shifts $p_x$, larger group size $G$ raises the mixed-group probability at fixed $p_x$, and rollout budget $N$ governs how often rare wins appear. At step 25 (`1.9%` mean `pass@1`), 5 probe steps (`25` groups across five seeds) missed full-episode successes completely. Over 20 online training steps, rare successes did appear. Moreover, because the multi-turn trainer assigns separate binary rewards to turns 1 and 2, early updates can lift $p_x$ mid-run so later steps encounter mixed groups even more often. What looked like a sharp checkpoint cliff under a short probe depended jointly on starting accuracy, group size $G$, and rollout budget $N$. Because one step-25 seed regressed on single-tool calls, step 50 remained the first checkpoint combining strong held-out gains with full retention across all five seeds.

![Competence map and matched RL efficacy](figures/competence_and_efficacy.png)

*Figure 3. (A) Five-seed checkpoint curve across weighted-replay SFT steps `0–100`. The vertical dashed line marks step 50, the first checkpoint passing the pre-specified threshold (labeled `frozen selector` on the plot). (B) Earlier three-seed, 10-step pilot from step 100, annotated to two decimal places (`mean +5.21 pp`, 95% CI `[-6.65, +17.07]`). (C) Fresh five-seed, 20-step RL block where both step 25 (`+6.3 pp`, one seed regressed) and step 50 (`+20.3 pp`, all seeds preserved) beat matched `lr=0` controls in every seed. Points are seed gains, and diamonds with bars mark means and two-sided 95% Student-t intervals.*

## GRPO vs. Dr. GRPO: does objective normalization matter?

Once five-seed gains replicated cleanly at step 50, we tested how much the two normalization choices separating GRPO and Dr. GRPO mattered. Standard GRPO divides each prompt's advantages by $\sigma$ (upweighting low-variance prompts) and divides each turn's token loss by its realized length (shrinking per-token updates on longer completions). Dr. GRPO removes division by $\sigma$ and normalizes token loss by the fixed maximum generation length $L_{\max}$.

Because our multi-turn trainer runs single-epoch, unclipped, reference-free updates ($\beta = 0$) at batch size `1`, it isolates those two choices cleanly. For a prompt $x$ with $G$ sampled trajectories, let $a_{i,m}$ be rollout $i$'s generated tokens at assistant turn $m$ given context $c_{i,m}$, and let $r_{i,m}$ be that turn's binary reward. Applying either the GRPO or Dr. GRPO advantage formula across the $G$ rewards at turn $m$ produces a detached turn advantage $A_{i,m}$, and the single-prompt loss is:

```math
\begin{aligned}
\mathcal{L}(\theta)
&= -\frac{1}{3G}\sum_{i=1}^{G}\sum_{m=1}^{3}
   \frac{A_{i,m}}{Z_{i,m}}
   \sum_{t=1}^{\lvert a_{i,m} \rvert} \log \pi_\theta(a_{i,m,t} \mid c_{i,m}, a_{i,m,\lt t}), \\[8pt]
Z_{i,m}
&= \begin{cases}
   \lvert a_{i,m} \rvert, & \text{response-length (GRPO)}, \\[4pt]
   L_{\max}, & \text{fixed-budget (Dr. GRPO)}.
   \end{cases}
\end{aligned}
```

Under this reference-free ($\beta = 0$), fixed-budget multi-turn loss at $G = 4$, REINFORCE Leave-One-Out (RLOO) advantages reduce algebraically to a constant multiple of Dr. GRPO's mean-centered advantages:

```math
A_{i,m}^{\mathrm{RLOO}}
= r_{i,m} - \frac{1}{G - 1}\sum_{j \ne i} r_{j,m}
= \frac{G}{G - 1}(r_{i,m} - \mu_m)
= \frac{4}{3}\,A_{i,m}^{\mathrm{DrGRPO}},
```

where $\mu_m$ is the group mean reward at turn $m$. Because substituting leave-one-out advantages here simply scales the entire loss by `4/3`, we did not spend a separate arm on a rescaled duplicate. In single-turn settings with a nonzero KL penalty, full RLOO also subtracts a sequence-level KL term and omits $1/L_{\max}$.

Starting from the same five step-50 checkpoints on a fresh 20-step block with matched `lr=0` controls (`64` held-out rollouts per seed), we crossed GRPO vs. Dr. GRPO advantage scaling against response-length vs. fixed-budget ($L_{\max} = 64$) loss normalization. All four variants beat their matched `lr=0` controls in every seed and passed every retention check:

| Advantage | Loss normalization | Mean gain | Paired 95% CI | Positive seeds |
|---|---|---:|---:|---:|
| Standardized (GRPO) | Response length | +17.2 pp | `[+9.1, +25.3]` | 5/5 |
| Centered (Dr. GRPO) | Response length | +17.5 pp | `[+7.7, +27.3]` | 5/5 |
| Standardized (GRPO) | Fixed budget ($L_{\max}$) | +21.9 pp | `[+12.3, +31.5]` | 5/5 |
| Centered (Dr. GRPO) | Fixed budget ($L_{\max}$) | +22.2 pp | `[+15.4, +29.0]` | 5/5 |

Before running the experiment, we chose the direct Dr. GRPO minus GRPO comparison (centered + fixed budget minus standardized + response length). On held-out accuracy, seed differences were `+9.4`, `0.0`, `+4.7`, `0.0`, and `+10.9` points (mean `+5.0` points, 95% CI `[-1.3, +11.3]`). Switching to fixed-budget normalization shifted mean gains by `+4.7` points under both advantage estimators, whereas dropping standard-deviation scaling shifted mean gains by `+0.3` points under both normalizers, yet no accuracy contrast excluded zero. Positive RLVR learning replicated across all four cells without cleanly ranking them on accuracy, and failing to separate them statistically does not show they are identical.

Completion length moved cleanly in every seed. Under the same Dr. GRPO minus GRPO comparison, dropping both normalizers shortened mean held-out completions in all five seeds by `-4.8`, `-4.6`, `-1.6`, `-12.0`, and `-3.5` tokens (mean `-5.3` tokens, 95% CI `[-10.2, -0.4]`), while `pass@4` stayed identical in every seed. Because valid calculator episodes follow a nearly fixed grammar, shorter completions reflect fewer or less verbose failures alongside compact passing episodes: normalizing by fixed $L_{\max}$ stops diluting per-token penalties on long incorrect outputs. Removing both normalizers reduced response length reliably without changing how many prompts the model solved within four tries.

![Objective-factorization results](figures/objective_factorization.png)

*Figure 4. (A) All four GRPO and Dr. GRPO normalization variants beat matched `lr=0` controls across all five seeds on the fresh 20-step block. (B) The pre-specified Dr. GRPO minus GRPO accuracy contrast (`+5.0 pp`) had a 95% CI crossing `0.0%`. (C) The same comparison shortened mean held-out completions in all five seeds (`-5.3` tokens, 95% CI strictly below `0`). Points are paired seed differences, and diamonds with bars mark means and two-sided 95% Student-t intervals.*

## What this shows, and how it fits the literature

To see why support and reward credit decouple across all twelve stages, consider an episodic multi-turn objective with trajectory reward $R(x, \tau)$ and any prompt-only baseline $b(x)$:

```math
\begin{aligned}
J(\theta) &= \mathbb{E}_{x,\,\tau \sim P_\theta(\cdot \mid x)}\!\left[R(x, \tau)\right], \\[6pt]
\nabla_\theta J(\theta) &= \mathbb{E}_{x,\,\tau \sim P_\theta(\cdot \mid x)}\!\left[(R(x, \tau) - b(x)) \sum_{m=1}^{3} \nabla_\theta \log \pi_\theta(a_m \mid c_m)\right].
\end{aligned}
```

Because the environment transitions do not depend on $\theta$, they drop out of the log-trajectory gradient while still determining which trajectories $\tau$ enter the expectation. Our practical trainer departs from this unbiased episodic gradient in two deliberate ways: it replaces $R(x, \tau) - b(x)$ with turn-specific group advantages $A_{i,m}$ for denser intermediate credit, and it scales each turn's log-probability sum by $1/Z_{i,m}$, which introduces the length and variance weighting measured above.

Even with those modifications, the same core split holds. The verifier supplies the advantage weights, while the current policy $\pi_\theta$ controls which trajectories ever get sampled. That split explains why cold-start SFT and RL-zero coexist in [DeepSeek-R1](https://arxiv.org/abs/2501.12948). A large base model can already sample working reasoning paths within a finite rollout budget without cold-start SFT, whereas a 0.6B model on an exact multi-turn tool task started outside that support. Multi-turn cold-start SFT moved valid trajectories into the rollout distribution, and RLVR then lifted held-out accuracy. Our gains establish higher `pass@1` under $G = 4$, which alone cannot distinguish probability sharpening from genuinely new solution modes. As [Yue et al.](https://arxiv.org/abs/2504.13837) show, separating the two requires evaluating `pass@k` at much larger $k$.

In multi-turn tool use, exposing real environment observations during SFT is the decisive step. Because early actions change every downstream observation, single-turn demonstrations leave a policy calibrated to static text while failing under live tool outputs. That connects our multi-turn SFT jump directly to on-policy distillation: [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) trains on student rollouts to close train-inference mismatch, [Step-wise On-policy Distillation (SOD)](https://arxiv.org/abs/2605.07725) shows how an early agent mistake cascades across later observations, and [Self-Supervised On-Policy Distillation (SSOPD)](https://arxiv.org/abs/2605.17497) turns correct-vs-wrong contrasts inside a mixed group into dense token-level supervision.

Seen together, off-policy trajectory SFT, on-policy distillation, and sparse RLVR sit along one spectrum trading off state coverage, feedback density, and freedom from imitating a teacher's wording. We did not run an on-policy distillation arm here, making hybrid training (dense teacher guidance to cover student states quickly, followed by RLVR once mixed groups appear) a natural next experiment.

Our checkpoint curve and normalization study also align with recent analyses of group-relative policy gradients. The [group-standard-deviation identity](https://arxiv.org/abs/2607.00152) frames GRPO, Dr. GRPO, and DAPO as three operations on group reward dispersion, showing why mixed groups drive updates while zero-variance groups contribute nothing. [RLOO](https://arxiv.org/abs/2402.14740) clarifies why leave-one-out reduces to a constant multiple of mean-centered advantages at fixed $G$, and [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) (Dr. GRPO) identifies the length bias from GRPO's normalizers, which our 2x2 study separated empirically from `pass@4`. Across the full sequence, solving support, forgetting, and held-out evaluation against matched controls mattered far more to whether RLVR worked than tuning the normalization denominator.

![Decision map for the complete experimental sequence](figures/study_decision_map.png)

*Figure 5. Summary of all twelve experimental stages across five checks (`Reward varies`, `Target reachable`, `Prior skills preserved`, `RL > matched control`, and `Objective factor isolated` on accuracy). Row 12 is marked `Unclear` because accuracy contrasts crossed zero even though completion length shifted cleanly. Green marks a passed check, red marks a failed check, yellow marks an inconclusive interval or diagnostic run, and grey dashes mark downstream checks intentionally skipped. Infrastructure checks appear at the top separately from learning results.*

## Scope and next experiments

Several boundaries limit how far these results carry. Our main two-tool runs used one 0.6B instruction model, rank-4 query/value LoRA, a two-step calculator grammar, and binary exact-match rewards. Larger models, full fine-tuning, longer heterogeneous tool chains, and partial or shaped rewards remain untested.

Statistically, three- and five-seed intervals show seed variance plainly, yet the earlier 10-step pilot from step 100 and the later 20-step studies from steps 25 and 50 varied starting checkpoint, prompt pool, seed count, and budget together. Our retention check likewise tested raw Python repair, single-tool calls, and exact formatting rather than general language or safety benchmarks. Finally, `pass@1` and `pass@4` measure short-budget performance rather than large-$k$ capability expansion, and we have not yet run a matched on-policy distillation baseline.

Five follow-up experiments would settle those open questions cleanly:

1. Run SFT steps `0, 25, 50, 75, 100` under one shared 20-step RL protocol and fresh prompt stream to separate a smooth sample-efficiency curve from a sharp threshold.
2. Compare single-turn SFT, multi-turn trajectory SFT, step-wise on-policy distillation, sparse RLVR, and hybrid distillation plus RLVR under matched token and rollout budgets, tracking mixed-group rate, accuracy, and retention.
3. Evaluate SFT and RL-trained checkpoints at much larger $k$ (`pass@k`) to test whether RL discovers novel trajectories or sharpens existing probability mass.
4. Cross group size $G$ with dynamic resampling of zero-variance prompts (tracking gain per generated token), and run a higher-power GRPO vs. Dr. GRPO factorial at matched gradient scale to separate the two normalization main effects and report completion length per cell.
5. Extend tool chains and perturb returned tool outputs, using hidden test cases and perturbed inputs to verify the policy genuinely conditions on returned observations rather than memorized surface patterns.

Whether a small model gains from RLVR depends jointly on four measurable conditions: whether multi-turn solutions lie inside the policy's support, how often the rollout budget produces mixed groups, whether earlier skills survive updates without forgetting, and whether held-out gains beat a matched `lr=0` control. Checking those four pieces separately turned a string of zero rewards, regressions, and noisy pilots into a repeatable training recipe.

### Reproducibility

Every main experiment ran inside Minilab using native model import (`scripts/import_hf.py` for Qwen3-0.6B), cold-start SFT (`scripts/sft.py --dataset structured_output --structured-curriculum ...` across `basic`, `hard`, `chain_weighted`, `two_tool`, `replay_balanced`, and `canonical_replay`), and multi-turn RLVR (`scripts/grpo.py --algorithm agentic_trajectory --task calculator_trajectory`, crossing `--agentic-advantage-estimator` and `--agentic-loss-normalizer` in the GRPO vs. Dr. GRPO study). Per-step RL runs log reward statistics, mixed-group rates, per-turn component accuracies, per-turn advantage magnitudes, completion lengths, latencies, and token throughput to `online_rl_metrics.jsonl`, write sampled rollouts to `trajectories.jsonl` when `--rl-trace-samples > 0`, and record wall time and peak CUDA memory (`max_memory_allocated_gb`, `max_memory_reserved_gb`) in `run_metrics.json`. All reported results use the corrected EOS-termination and visible-test evaluation rules.
