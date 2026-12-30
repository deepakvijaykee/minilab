# Sample output

```text
Estimated VRAM (rough planning estimate)
- model: gpt-10m (gpt, 7,343,360 params)
...
Fits 8.0 GB budget: yes
Note: estimator output is approximate; use actual peak memory after a run for published tables.

Data: tinystories train=... eval=...
GPT: 7,343,360 params
  step 500 eval loss: ...
  step 1000 eval loss: ...
  saved checkpoints/local_training/lm/step_1000
Training: 100%|██████████| 1000/1000 [..., loss=..., lr=...]

  run metrics: duration=...s
  peak CUDA memory: allocated=... GB reserved=... GB
  wrote checkpoints/local_training/lm/run_metrics.json

Eval perplexity: ...
  once upon a time ...
  the little dog ...
  she was very happy ...
```

`train` and `eval` counts are packed `seq_len` token chunks rather than
raw story counts, and `peak CUDA memory` prints only on GPU runs. The
reported parameter count (`7,343,360`) is for the default 4,096-token BPE
tokenizer. With a larger vocabulary the weight-tied embedding table grows
proportionally, so a 16,384-token `gpt-10m` lands at 10.49M parameters.
