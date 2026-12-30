# Expected signals

## Saved checkpoint layout

`checkpoints/imported/<model>/` is a self-contained native checkpoint directory:

- `model.pt`, `config.json`, `model_type.txt`: native `GPT` weights, `GPTConfig`, and model marker (`GPT`).
- `tokenizer.json` and `hf_tokenizer/`: Minilab's `HFTokenizer` wrapper referencing the local copy of the Hugging Face tokenizer and its chat template.
- `run_meta.json`: tokenizer hash and HF source metadata (`repo`, `alias`, `model_type`), verified by downstream trainers so mismatched tokenizers fail fast.
- `import_meta.json`: native config and, when `VERIFY=1`, the recorded logit comparison.

## Checking logit match

With `VERIFY=1`, `scripts/import_hf.py` compares fp32 logits from the Hugging Face model and the imported native `GPT` on `"The capital of France is"`. Values around `1e-5` (SmolLM2-135M typically lands near `5e-6`, Qwen3-0.6B near `4.5e-5`) are normal fp32 accumulation differences. A `max_abs_diff` above `1e-3` points to a real weight-mapping bug—such as a transposed projection, wrong `rope_base`, missing Q/K norm weight, or untied embeddings—and should be fixed before training on the checkpoint.
