# Expected signals

The importer creates a self-contained checkpoint directory at `checkpoints/imported/<model>/`:

- `model.pt`, `config.json`, `model_type.txt`: native `GPT` weights, config, and family marker (`GPT`).
- `tokenizer.json` and `hf_tokenizer/`: Minilab's `HFTokenizer` JSON wrapper pointing at the local copy of the Hugging Face tokenizer.
- `run_meta.json`: tokenizer signature and HF source metadata, checked by downstream trainers so mismatched tokenizers fail fast.
- `import_meta.json`: source repo/alias, native config, and (when `VERIFY=1`) the logit-check summary.

With `VERIFY=1`, `scripts/import_hf.py` compares fp32 logits from the Hugging Face model and the converted native `GPT` on `"The capital of France is"`. A `max_abs_diff` around `1e-5` or lower is normal fp32 accumulation noise (SmolLM2-135M typically lands around `5e-6`). Anything above `1e-3` points to a real conversion bug (such as wrong `rope_base`, `norm_eps`, weight tying, or a mismatched projection), and you should not train on the resulting checkpoint.
