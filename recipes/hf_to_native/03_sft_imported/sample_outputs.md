# Sample output

```text
Loaded checkpoints/imported/smollm2-135m (gpt, 134,515,008 params)
Alpaca: 500 examples
  saved checkpoints/imported/smollm2-135m-sft/step_100
Training: 100%|██████████| 100/100 [..., loss=..., lr=...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/imported/smollm2-135m-sft/run_metrics.json

--- After SFT ---
  Q: Give three tips for staying healthy.
  A: ...
```

The parameter count above is for SmolLM2-135M. For `smollm2-360m` it
is `361,821,120 params`, with the rest of the output format identical because
the trainer logging is shared across model sizes.
