# 03 SFT imported model

Runs native Minilab supervised fine-tuning (`scripts/sft.py`) on a checkpoint imported by recipe `02`, using the same Alpaca trainer as `recipes/local_training/02_sft_tiny_instruct/`.

```bash
bash recipes/hf_to_native/03_sft_imported/run.sh
```

By default, this loads `IMPORT_DIR=checkpoints/imported/${MODEL}` (default `MODEL=smollm2-135m`, providing both `CHECKPOINT` and `TOKENIZER`) and trains for 100 steps on 500 Alpaca examples at `BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=2e-5`, and `WARMUP_STEPS=10`. Output saves to `checkpoints/imported/${MODEL}-sft/step_<MAX_STEPS>` (see `config.yaml` for defaults).

The learning rate (`2e-5`) is lower than the `1e-4` used in the from-scratch SFT recipe because the imported weights are already pretrained and larger steps quickly degrade them. To run on SmolLM2-360M or train longer:

```bash
MODEL=smollm2-360m MAX_STEPS=200 bash recipes/hf_to_native/03_sft_imported/run.sh
```

If you change `MAX_STEPS`, pass the resulting `step_<MAX_STEPS>` path as `SFT_CHECKPOINT` in recipe `04`.
