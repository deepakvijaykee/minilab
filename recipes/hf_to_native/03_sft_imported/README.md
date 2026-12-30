# 03 SFT imported model

Runs native Minilab supervised fine-tuning (`scripts/sft.py`) on a checkpoint imported by stage 02, using the same Alpaca trainer as `recipes/local_training/02_sft_tiny_instruct/`.

```bash
bash recipes/hf_to_native/03_sft_imported/run.sh
```

## Defaults and overrides

Defaults load `IMPORT_DIR=checkpoints/imported/${MODEL}` (`MODEL=smollm2-135m`, supplying both `CHECKPOINT` and `TOKENIZER`) and train for 100 steps on 500 Alpaca examples (`BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=2e-5`, `WARMUP_STEPS=10`), saving to `checkpoints/imported/${MODEL}-sft/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

The default learning rate (`2e-5`) is much lower than the `1e-4` used in from-scratch SFT because pretrained weights degrade quickly under large updates. To run on SmolLM2-360M or train longer:

```bash
MODEL=smollm2-360m MAX_STEPS=200 bash recipes/hf_to_native/03_sft_imported/run.sh
```

If you change `MAX_STEPS`, pass the resulting `step_<MAX_STEPS>` path as `SFT_CHECKPOINT` in stage 04.

## Native LoRA and structured-output SFT

You can attach native Q/V LoRA adapters directly to any imported checkpoint:

```bash
python scripts/sft.py \
  --tokenizer checkpoints/imported/qwen3-0.6b/tokenizer.json \
  --checkpoint checkpoints/imported/qwen3-0.6b \
  --save-dir checkpoints/imported/qwen3-0.6b-lora-sft \
  --lora-rank 8 \
  --lora-alpha 16 \
  --max-steps 100
```

Only adapter weights are passed to the optimizer. Because `--resume-from` restores the saved adapter layout automatically, `--lora-rank` and `--lora-alpha` are checkpoint-creation flags and should not be repeated when resuming.

Imported instruction tokenizers serialize supervised conversations with their saved chat template, masking prompt tokens from loss and supervising assistant tokens through the turn terminator. For the deterministic exact-envelope curriculum, pass `--dataset structured_output`; unlike Alpaca loading, it drops examples that would be truncated so the model never trains on broken closing tags.
