# 05 GRPO imported model

Stage 05 runs native Minilab RLVR (`scripts/grpo.py`) with the deterministic GSM8K verifier on an imported and aligned checkpoint.

```bash
bash recipes/hf_to_native/05_grpo_imported/run.sh
```

## Defaults, starting checkpoint, and scaling

By default, `POLICY_CHECKPOINT` continues sequentially from stage 04's SimPO checkpoint (`checkpoints/imported/smollm2-135m-simpo/step_50`). To skip preference optimization and compare RLVR starting directly from stage 03's SFT checkpoint:

```bash
POLICY_CHECKPOINT=checkpoints/imported/smollm2-135m-sft/step_100 bash recipes/hf_to_native/05_grpo_imported/run.sh
```

Defaults run GRPO on `smollm2-135m` for 25 outer steps over 100 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=5e-6`, `WARMUP_STEPS=5`, `EVAL_EXAMPLES=20`), loading `TOKENIZER=checkpoints/imported/${MODEL}/tokenizer.json` and writing to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>` (see `config.yaml`). Override `ALGORITHM=` to test `rloo`, `gspo`, `dapo`, or `ppo` (`run.sh` omits `--num-generations` automatically for `ppo`).

Per-step cost is substantially heavier here than on the 7.3M local model: each outer step samples `BATCH_SIZE * NUM_GENERATIONS` completions and runs 4 inner update epochs while holding both the trainable policy and a frozen 135M reference model in memory. When scaling up for genuine GSM8K gains, increase `NUM_GENERATIONS` (to 4 or 8) and `MAX_STEPS` together: adding steps at group size 2 repeats the same low rate of mixed-reward groups, while expanding group size over only 25 steps gives the optimizer too few updates to use the richer gradient signal.
