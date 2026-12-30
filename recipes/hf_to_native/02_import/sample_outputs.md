# Sample output

```text
Imported HuggingFaceTB/SmolLM2-135M -> checkpoints/imported/smollm2-135m
Tokenizer: checkpoints/imported/smollm2-135m/tokenizer.json
Checkpoint: checkpoints/imported/smollm2-135m
Logit check: max_abs_diff=4.768e-06 mean_abs_diff=2.146e-07
```

`Logit check:` prints only when `VERIFY=1` (the default). Unsupported architectures such as `gemma3-270m` exit early with a validation error from `_native_config` before writing any checkpoint files.
