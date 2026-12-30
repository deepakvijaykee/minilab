# 02 Import HF to native

Stage 02 converts a compatible Hugging Face causal language model into Minilab's native `GPT` checkpoint format. Once converted, the checkpoint loads through the same code path as a from-scratch model, so `scripts/sft.py`, `scripts/preference.py`, `scripts/grpo.py`, and `scripts/generate.py` work directly on it without Hugging Face training wrappers.

```bash
bash recipes/hf_to_native/02_import/run.sh
```

## Defaults and verification

Defaults are `MODEL=smollm2-135m`, `SAVE_DIR=checkpoints/imported/${MODEL}`, `MAX_SEQ_LEN=512`, `DEVICE=cpu`, and `VERIFY=1`. With `VERIFY=1`, `scripts/import_hf.py` runs both the Hugging Face model and the imported native `GPT` on `"The capital of France is"` in fp32 and prints the maximum and mean absolute logit difference. Import defaults to CPU to avoid GPU memory pressure, or pass `DEVICE=cuda` for faster checks on larger models:

```bash
MODEL=qwen3-0.6b DEVICE=cpu bash recipes/hf_to_native/02_import/run.sh
MODEL=smollm2-360m DEVICE=cuda bash recipes/hf_to_native/02_import/run.sh
```

After import, pass the checkpoint directory and its `tokenizer.json` to any native training script:

```bash
python scripts/sft.py \
  --tokenizer checkpoints/imported/smollm2-135m/tokenizer.json \
  --checkpoint checkpoints/imported/smollm2-135m \
  --save-dir checkpoints/imported/smollm2-135m-sft
```

## Supported models

`_native_config` in `scripts/import_hf.py` checks compatibility before copying weights: `model_type` in `{"llama", "qwen3"}`, `hidden_act="silu"`, `attention_bias=false`, `mlp_bias=false`, `tie_word_embeddings=true`, and `attention_dropout=0` (plus no sliding-window attention on Qwen3). SmolLM2 maps through the Llama path, while dense Qwen3 preserves its explicit `attention_head_dim` and per-head Q/K normalization. Gemma 3 fails this check upfront so unmapped architectures never produce a checkpoint that loads cleanly while generating wrong logits.
