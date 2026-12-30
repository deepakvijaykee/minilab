# Sample output

```text
Estimated VRAM (rough planning estimate)
- model: gpt-10m (gpt, 7,343,360 params)
...
Fits 8.0 GB budget: yes
Note: estimator output is approximate; use actual peak memory after a run for published tables.

Trainable: checkpoints/local_training/sft/step_500 (gpt, 7,343,360 params)
Frozen reference: /path/to/minilab/checkpoints/local_training/sft/step_500
GSM8K: train=500 test=50

RL budget summary
  model parameters: 7,343,360
  trainable parameters: 7,343,360
  reference parameters: 7,343,360
  sequence length: 512
  max new tokens: 64
  batch size: 1
  rollout multiplier: 2
  optimizer: adamw
  rough estimated VRAM: ... GB / 8.0 GB
  actual peak memory will be written to run_metrics.json

  saved checkpoints/local_training/grpo/step_100
Training: 100%|██████████| 100/100 [...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/local_training/grpo/run_metrics.json

--- After GRPO (held-out gsm8k test) ---
  Q: Question: Natalia sold clips to 48 of her friends in April...
  A: ...  (predicted=48, expected=72, WRONG)

gsm8k subset (50) accuracy: 3.0/50 = 6.0%
```

DAPO does not print the `Frozen reference` line because it has no
reference model to load. Setting `EVAL_EXAMPLES=0` changes the summary
line to `gsm8k accuracy: <correct>/<total> = <pct>%` and runs the
full GSM8K test split rather than a fixed subset, which produces a
tighter estimate at the cost of a longer eval pass.
