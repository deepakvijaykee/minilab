# 02 Import HF to native

Converts a compatible Hugging Face causal LM into Minilab's native `GPT` checkpoint format so `scripts/sft.py`, `scripts/preference.py`, `scripts/grpo.py`, and `scripts/generate.py` can load it directly.

```bash
bash recipes/hf_to_native/02_import/run.sh
```

Defaults are `MODEL=smollm2-135m`, `SAVE_DIR=checkpoints/imported/${MODEL}`, `MAX_SEQ_LEN=512`, `DEVICE=cpu`, and `VERIFY=1`. With `VERIFY=1`, `scripts/import_hf.py` forwards both the original HF model and the mapped native `GPT` on `"The capital of France is"` and prints the maximum and mean absolute logit difference. Import defaults to CPU to avoid GPU memory pressure; pass `DEVICE=cuda` for faster verification on larger checkpoints:

```bash
MODEL=smollm2-360m DEVICE=cuda bash recipes/hf_to_native/02_import/run.sh
```

Once imported, pass the checkpoint directory and its `tokenizer.json` to any native training script:

```bash
python scripts/sft.py \
  --tokenizer checkpoints/imported/smollm2-135m/tokenizer.json \
  --checkpoint checkpoints/imported/smollm2-135m \
  --save-dir checkpoints/imported/smollm2-135m-sft
```

## Supported models

`_native_config` in `scripts/import_hf.py` currently accepts Llama-compatible checkpoints with `model_type="llama"`, `hidden_act="silu"`, `attention_bias=false`, `mlp_bias=false`, and `tie_word_embeddings=true`. Among the curated presets, the SmolLM2 models pass this check; Qwen3 and Gemma 3 are rejected upfront until dedicated weight mappings are added and verified.
