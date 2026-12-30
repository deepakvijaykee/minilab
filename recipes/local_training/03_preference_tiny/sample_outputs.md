# Sample output

```text
Estimated VRAM (rough planning estimate)
- model: gpt-10m (gpt, 7,343,360 params)
...
Fits 8.0 GB budget: yes
Note: estimator output is approximate; use actual peak memory after a run for published tables.

Trainable: checkpoints/local_training/sft/step_500 (gpt, 7,343,360 params)
Frozen reference: /path/to/minilab/checkpoints/local_training/sft/step_500
hh: 1000 examples for dpo
  saved checkpoints/local_training/preference_dpo/step_300
Training: 100%|██████████| 300/300 [..., loss=..., lr=...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/local_training/preference_dpo/run_metrics.json

--- After DPO ---
  Q: What makes a good friend?
  A: ...
```

`Frozen reference:` prints the resolved absolute path for reference-based methods (`dpo`, `ipo`, `kto`) and is omitted for reference-free algorithms (`simpo`, `orpo`, `cpo`, `repo`), which save to `checkpoints/local_training/preference_<algorithm>/step_<MAX_STEPS>`. For `kto`, the dataset line reports `2000 examples for kto` because each preference pair splits into two binary rows.
