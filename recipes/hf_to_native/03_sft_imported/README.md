# 03 SFT imported model

Stage 03 runs Minilab's native SFT trainer (`scripts/sft.py`) on a checkpoint converted in stage 02, letting you compare supervised fine-tuning on a real pretrained baseline directly against `recipes/local_training/02_sft_tiny_instruct/` under identical code.

```bash
bash recipes/hf_to_native/03_sft_imported/run.sh
```

## Defaults and learning-rate scaling

Defaults load `IMPORT_DIR=checkpoints/imported/${MODEL}` (`MODEL=smollm2-135m`, providing both `CHECKPOINT` and `TOKENIZER`) and train for 100 steps on 500 Alpaca examples (`BATCH_SIZE=1`, `SEQ_LEN=512`, `LR=2e-5`, `WARMUP_STEPS=10`), saving to `checkpoints/imported/${MODEL}-sft/step_<MAX_STEPS>`. See `config.yaml` for all overrides.

Notice that `LR=2e-5` is five times smaller than the `1e-4` used in from-scratch SFT: an imported model already carries rich general-text representations that degrade rapidly under large gradient steps. To scale up to SmolLM2-360M or train longer:

```bash
MODEL=smollm2-360m MAX_STEPS=200 bash recipes/hf_to_native/03_sft_imported/run.sh
```

If you change `MAX_STEPS`, pass the resulting `step_<MAX_STEPS>` path as `SFT_CHECKPOINT` in stage 04.

## Native Q/V LoRA and structured-output curricula

For parameter-efficient adaptation on larger sub-1B models such as Qwen3-0.6B, attach native Q/V LoRA adapters directly through `scripts/sft.py`:

```bash
python scripts/sft.py \
  --tokenizer checkpoints/imported/qwen3-0.6b/tokenizer.json \
  --checkpoint checkpoints/imported/qwen3-0.6b \
  --save-dir checkpoints/imported/qwen3-0.6b-lora-sft \
  --lora-rank 8 \
  --lora-alpha 16 \
  --max-steps 100
```

Only LoRA adapter weights are passed to the optimizer. Because `--resume-from` restores the saved adapter layout from the checkpoint automatically, `--lora-rank` and `--lora-alpha` are creation-time flags and must not be repeated when resuming.

Imported instruction tokenizers serialize supervised examples with their saved chat template, masking prompt tokens from the loss and supervising assistant tokens down to the turn terminator. For deterministic exact-envelope training ahead of online RL, pass `--dataset structured_output` (with `--structured-curriculum` selecting `basic`, `hard`, `chain_weighted`, `two_tool`, `replay_balanced`, or `canonical_replay`). Unlike Alpaca loading, that curriculum drops any example that would truncate so the model never learns a broken closing envelope.
