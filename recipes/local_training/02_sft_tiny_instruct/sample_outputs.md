# Sample output

```text
Estimated VRAM (rough planning estimate)
- model: gpt-10m (gpt, 7,343,360 params)
...
Fits 8.0 GB budget: yes
Note: estimator output is approximate; use actual peak memory after a run for published tables.

Loaded checkpoints/local_training/lm/step_1000 (gpt, 7,343,360 params)
Alpaca: 2000 examples
  saved checkpoints/local_training/sft/step_500
Training: 100%|██████████| 500/500 [..., loss=..., lr=...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/local_training/sft/run_metrics.json

--- After SFT ---
  Q: Give three tips for staying healthy.
  A: ...

  Q: What is the capital of France?
  A: ...

  Q: Explain gravity.
  A: ...
```

Exact response text varies across seeds; the main sign that SFT worked is that completions answer the prompt format instead of continuing like TinyStories narration.
