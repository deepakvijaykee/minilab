# Sample output

```text
Trainable: checkpoints/imported/smollm2-135m-simpo/step_50 (gpt, 134,515,008 params)
Frozen reference: /path/to/minilab/checkpoints/imported/smollm2-135m-simpo/step_50
GSM8K: train=100 test=20

RL budget summary
  model parameters: 134,515,008
  trainable parameters: 134,515,008
  reference parameters: 134,515,008
  sequence length: 512
  max new tokens: 64
  batch size: 1
  rollout multiplier: 2
  optimizer: adamw
  rough estimated VRAM: ... GB / 8.0 GB
  actual peak memory will be written to run_metrics.json

  saved checkpoints/imported/smollm2-135m-grpo/step_25
Training: 100%|██████████| 25/25 [...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/imported/smollm2-135m-grpo/run_metrics.json

--- After GRPO (held-out gsm8k test) ---
  Q: Question: Natalia sold clips to 48 of her friends in April...
  A: ...  (predicted=24, expected=72, WRONG)

gsm8k subset (20) accuracy: 1.0/20 = 5.0%
```

At 25 steps, `scripts/grpo.py` (`log_every=50`) does not append `loss`/`lr` to the progress bar, and accuracy over 20 test problems swings widely by seed. Reference-free methods such as `dapo` omit `Frozen reference:` and report `reference parameters: 0` in the budget summary.
