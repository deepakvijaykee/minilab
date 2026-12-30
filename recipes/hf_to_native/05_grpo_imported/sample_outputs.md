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

The accuracy number swings widely from seed to seed at this scale, and
a single-digit value is the expected range for the default budget.
It says more about how little signal twenty-five steps of two-generation
rollouts can carry than about the RLVR method itself.
