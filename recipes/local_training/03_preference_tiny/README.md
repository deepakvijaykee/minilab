# 03 Preference tiny

Runs offline preference optimization on the SFT checkpoint from recipe `02` via `scripts/preference.py`.

```bash
bash recipes/local_training/03_preference_tiny/run.sh
```

By default, this runs DPO on 1,000 Anthropic HH-RLHF pairs starting from `checkpoints/local_training/sft/step_500`, training for 300 steps at `BATCH_SIZE=2`, `SEQ_LEN=512`, `LR=1e-5`, `WARMUP_STEPS=30`, and `BETA=0.1`. Checkpoints save to `checkpoints/local_training/preference_${ALGORITHM}/step_<MAX_STEPS>` (see `config.yaml` for all overrides).

Switch algorithms with `ALGORITHM=` and datasets with `DATASET=` (`hh` or `ultrafeedback`):

```bash
ALGORITHM=simpo bash recipes/local_training/03_preference_tiny/run.sh
ALGORITHM=orpo DATASET=ultrafeedback bash recipes/local_training/03_preference_tiny/run.sh
```

The reference-based algorithms (`dpo`, `ipo`, `kto`) load a frozen copy of `SFT_CHECKPOINT` under `torch.no_grad()`, keeping a second copy of the model weights in memory and adding extra forward passes per step. Note that `kto` splits each pair into unpaired desirable/undesirable examples and requires an even `BATCH_SIZE >= 2` (the default `2` works out of the box).

The reference-free algorithms (`simpo`, `orpo`, `cpo`, `repo`) skip loading a reference model. `simpo`, `orpo`, and `repo` score length-averaged log-probabilities, while `cpo` pairs a contrastive margin with chosen-response NLL. `repo` uses a ReLU margin loss without `--beta` (`run.sh` omits it automatically).
