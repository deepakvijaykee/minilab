# 05 GRPO imported model

Runs native Minilab RLVR (`scripts/grpo.py`) with the GSM8K verifier reward on an imported checkpoint.

```bash
bash recipes/hf_to_native/05_grpo_imported/run.sh
```

By default, `POLICY_CHECKPOINT` starts from recipe `04`'s SimPO checkpoint (`checkpoints/imported/smollm2-135m-simpo/step_50`). To skip preference tuning and run GRPO directly on the SFT checkpoint from recipe `03`:

```bash
POLICY_CHECKPOINT=checkpoints/imported/smollm2-135m-sft/step_100 bash recipes/hf_to_native/05_grpo_imported/run.sh
```

By default, this runs GRPO on `smollm2-135m` for 25 steps over 100 training problems (`BATCH_SIZE=1`, `NUM_GENERATIONS=2`, `MAX_NEW_TOKENS=64`, `SEQ_LEN=512`, `LR=5e-6`, `EVAL_EXAMPLES=20`), loading `TOKENIZER=checkpoints/imported/${MODEL}/tokenizer.json` and saving to `checkpoints/imported/${MODEL}-${ALGORITHM}` (see `config.yaml` for defaults). Override `ALGORITHM=` to test other online RL variants such as `rloo`, `gspo`, `dapo`, or `ppo` (`run.sh` omits `--num-generations` for `ppo`).

Under default GRPO, each outer step samples `BATCH_SIZE * NUM_GENERATIONS` completions and runs 4 inner update epochs while holding both the trainable policy and a frozen 135M reference model in memory, so per-step wall time is much higher than on `gpt-10m`. When scaling beyond the smoke-test defaults for real GSM8K gains, increase `NUM_GENERATIONS` (to 4 or 8) and `MAX_STEPS` together: with only 2 generations per prompt, most groups tie on reward and produce zero advantage, while larger groups over only 25 steps take too few updates.
