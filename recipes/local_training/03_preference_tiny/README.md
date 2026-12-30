# 03 Preference tiny

Stage 03 runs preference fine-tuning via Direct Alignment Algorithms (`scripts/preference.py`) on the stage 02 SFT checkpoint. Instead of maximizing likelihood on a single target response as in SFT, these methods train directly on preference pairs—a prompt, a chosen response, and a rejected response—to raise the relative probability of the chosen response without training a separate reward model.

```bash
bash recipes/local_training/03_preference_tiny/run.sh
```

## Defaults and algorithm choices

Defaults run DPO on 1,000 Anthropic HH-RLHF pairs starting from `SFT_CHECKPOINT=checkpoints/local_training/sft/step_500`, training for 300 steps (`BATCH_SIZE=2`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=30`, `BETA=0.1`). Outputs save to `checkpoints/local_training/preference_${ALGORITHM}/step_<MAX_STEPS>` so different algorithms do not overwrite one another. See `config.yaml` for all overrides.

Switch algorithms with `ALGORITHM=` and datasets with `DATASET=` (`hh` or `ultrafeedback`):

```bash
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
ALGORITHM=orpo DATASET=ultrafeedback bash recipes/local_training/03_preference_tiny/run.sh
```

## Reference-policy vs. reference-free methods

- **With a reference policy (`dpo`, `ipo`, `kto`):** keep a frozen copy of `SFT_CHECKPOINT` under `torch.no_grad()` and regularize divergence from that reference policy with `BETA`. Model weights in GPU memory roughly double, though the no-gradient forward pass avoids doubling backprop activations. `kto` splits each preference pair into two unpaired binary examples (desirable and undesirable) and requires an even `BATCH_SIZE >= 2` (the default `2` works directly).
- **Reference-free (`simpo`, `orpo`, `cpo`, `repo`):** drop the frozen reference model altogether. `simpo` optimizes the length-averaged log-probability gap with a target margin (`--simpo-gamma`), `repo` applies a ReLU margin loss without `--beta` (omitted automatically by `run.sh`), `orpo` pairs chosen-response NLL with an odds-ratio penalty, and `cpo` combines a reference-free logistic preference loss with a weighted NLL term on the chosen response (`--cpo-alpha`).
