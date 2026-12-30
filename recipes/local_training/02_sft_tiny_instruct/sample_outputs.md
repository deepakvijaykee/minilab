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

The exact answer text moves seed to seed, which is the expected behavior
at this scale because the head is undertrained on factual content and
sampling temperature surfaces that uncertainty. The Q and A scaffolding,
in contrast, is stable across seeds and is the actual thing this stage
is trying to install.
