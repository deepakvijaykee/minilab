# 05 GRPO imported model

Runs native Minilab RLVR (`scripts/grpo.py`) with the GSM8K verifier reward on an imported checkpoint.

```bash
bash recipes/hf_to_native/05_grpo_imported/run.sh
```

## Defaults and overrides

By default, `POLICY_CHECKPOINT` starts from stage 04's SimPO checkpoint (`checkpoints/imported/smollm2-135m-simpo/step_50`). To skip preference tuning and run GRPO directly on the SFT checkpoint from stage 03:

```bash
POLICY_CHECKPOINT=checkpoints/imported/smollm2-135m-sft/step_100 bash recipes/hf_to_native/05_grpo_imported/run.sh
```

Defaults run GRPO on `smollm2-135m` for 25 steps over 100 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=5e-6`, `WARMUP_STEPS=5`, `EVAL_EXAMPLES=20`), reading `TOKENIZER=checkpoints/imported/${MODEL}/tokenizer.json` and saving to `checkpoints/imported/${MODEL}-${ALGORITHM}/step_<MAX_STEPS>` (see `config.yaml`). Override `ALGORITHM=` to test `rloo`, `gspo`, `dapo`, or `ppo` (`run.sh` omits `--num-generations` for `ppo`).

Under default GRPO, each step samples `BATCH_SIZE * NUM_GENERATIONS` completions and runs 4 inner update epochs while holding both the trainable policy and a frozen 135M reference model in memory, so per-step wall time is noticeably higher than on the 7.3M local model. When scaling beyond the smoke test for real GSM8K gains, raise `NUM_GENERATIONS` (to 4 or 8) and `MAX_STEPS` together: two generations per prompt leave most groups tied at zero advantage, while larger groups over only 25 steps take too few updates.
