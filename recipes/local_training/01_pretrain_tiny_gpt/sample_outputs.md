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

`train` and `eval` report packed `seq_len` token chunks rather than raw story counts, and `peak CUDA memory` prints only on GPU runs. Moving from a 4,096-token to a 16,384-token tokenizer grows `gpt-10m` from `7,343,360` to `10,489,088` parameters through the weight-tied embedding table.
