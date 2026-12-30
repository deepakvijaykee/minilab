# Expected signals

## Saved files

`checkpoints/imported/<model>/` is a self-contained native checkpoint directory containing:

- `model.pt`, `config.json`, `model_type.txt`: native `GPT` weights, config, and family marker (`GPT`).
- `tokenizer.json` and `hf_tokenizer/`: Minilab's `HFTokenizer` JSON wrapper pointing at the saved local copy of the Hugging Face tokenizer.
- `run_meta.json`: tokenizer signature and HF source metadata (`repo`, `alias`, `model_type`), checked by downstream trainers so mismatched tokenizers fail fast.
- `import_meta.json`: native config and, when `VERIFY=1`, the logit-parity summary.

## Logit verification

With `VERIFY=1`, `scripts/import_hf.py` compares fp32 logits between the source HF model and the imported native `GPT` on `"The capital of France is"`. A `max_abs_diff` around `1e-5` or lower is normal fp32 accumulation order (SmolLM2-135M usually lands around `5e-6`, Qwen3-0.6B around `4.5e-5`). Anything above `1e-3` signals a real mapping bug—such as a transposed projection, wrong `rope_base`, or missing normalization scale—and should be fixed before training on the checkpoint.
