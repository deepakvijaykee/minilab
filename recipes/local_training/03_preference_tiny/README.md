# 03 Preference tiny

Offline preference optimization moves beyond maximizing likelihood on single target responses: given pairs of chosen and rejected continuations, it increases the log-probability margin favoring preferred completions while keeping the policy anchored near stage 02's SFT distribution.

```bash
bash recipes/local_training/03_preference_tiny/run.sh
```

## Defaults and algorithm choices

Defaults run DPO on 1,000 Anthropic HH-RLHF pairs starting from `SFT_CHECKPOINT=checkpoints/local_training/sft/step_500`, training for 300 steps (`BATCH_SIZE=2`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=30`, `BETA=0.1`). Outputs save to `checkpoints/local_training/preference_${ALGORITHM}/step_<MAX_STEPS>` so runs for different objectives never overwrite one another. See `config.yaml` for all overrides.

Switch algorithms with `ALGORITHM=` and datasets with `DATASET=` (`hh` or `ultrafeedback`):

```bash
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
ALGORITHM=orpo DATASET=ultrafeedback bash recipes/local_training/03_preference_tiny/run.sh
```

## Reference-anchored vs. reference-free objectives

- **Reference-anchored (`dpo`, `ipo`, `kto`):** load a frozen copy of `SFT_CHECKPOINT` under `torch.no_grad()` and penalize divergence from it with strength `beta`. Resident model weights roughly double, though the no-gradient reference pass avoids doubling backprop activations. `kto` splits each pair into two unpaired binary examples (desirable and undesirable) and requires an even `BATCH_SIZE >= 2` (the default `2` works directly).
- **Reference-free (`simpo`, `orpo`, `cpo`, `repo`):** drop the frozen reference model and constrain drift with length-averaged log-probabilities, odds-ratio penalties, or explicit margins (`cpo` pairs a contrastive margin with chosen-response NLL). `repo` uses a ReLU margin without `--beta`, which `run.sh` omits automatically.
