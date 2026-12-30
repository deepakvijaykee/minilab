# Sample output

```text
Trainable: checkpoints/imported/smollm2-135m-sft/step_100 (gpt, 134,515,008 params)
hh: 200 examples for simpo
  saved checkpoints/imported/smollm2-135m-simpo/step_50
Training: 100%|██████████| 50/50 [..., loss=..., lr=...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/imported/smollm2-135m-simpo/run_metrics.json

--- After SIMPO ---
  Q: What makes a good friend?
  A: ...
```

With `ALGORITHM=dpo`, `ipo`, or `kto`, an extra `Frozen reference: /path/to/minilab/...` line prints directly after `Trainable:`, and output saves to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>`.
