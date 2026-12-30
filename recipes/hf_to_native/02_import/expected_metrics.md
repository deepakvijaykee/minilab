# Expected signals

## Saved checkpoint layout

`checkpoints/imported/<model>/` is a self-contained native checkpoint directory:

- `model.pt`, `config.json`, `model_type.txt`: native `GPT` weights, validated `GPTConfig`, and model marker (`GPT`).
- `tokenizer.json` and `hf_tokenizer/`: Minilab's `HFTokenizer` wrapper referencing the local copy of the upstream Hugging Face tokenizer and chat template.
- `run_meta.json`: tokenizer signature and HF source metadata (`repo`, `alias`, `model_type`), verified by every downstream trainer so mismatched tokenizers fail fast.
- `import_meta.json`: native config and, when `VERIFY=1`, the recorded logit-parity metrics.

## Interpreting logit parity

With `VERIFY=1`, `scripts/import_hf.py` compares fp32 logits from the Hugging Face model and the imported native `GPT` on `"The capital of France is"`. Values around `1e-5` (SmolLM2-135M typically lands near `5e-6`, Qwen3-0.6B near `4.5e-5`) reflect benign fp32 accumulation order. A `max_abs_diff` above `1e-3` indicates a real structural mismatch—such as a transposed projection, wrong `rope_base`, missing Q/K norm scale, or broken weight tying—and should be diagnosed before running any training on the checkpoint.
