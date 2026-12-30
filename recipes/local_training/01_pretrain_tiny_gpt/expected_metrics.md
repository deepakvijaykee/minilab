# Expected signals

At the end of the run, `checkpoints/local_training/lm/step_<MAX_STEPS>/` contains:

- `model.pt`, `config.json`, `model_type.txt`: weights, architecture config, and family marker (`GPT`).
- `trainer_state.pt`: optimizer, scheduler, scaler, dataloader, and RNG state for exact resume.
- `run_meta.json`: run signature, training config, and tokenizer hash verified on resume and downstream loads.
- `run_metrics.json`: wall time, throughput, and (on CUDA) peak allocated and reserved memory. A copy is also written to `checkpoints/local_training/lm/run_metrics.json`.

Before training starts, `estimate_vram.py` prints a rough VRAM breakdown. If the total exceeds your GPU memory, drop `BATCH_SIZE` or `SEQ_LEN` before running.

With a 4,096-token vocabulary, initial cross-entropy starts near `ln(4096) ≈ 8.32`. Loss falls quickly over the first couple hundred steps and should end well below 5 by step 1,000. The `tqdm` bar refreshes loss and learning rate every 100 steps, and validation runs every 500 steps (`step 500 eval loss: ...`, `step 1000 eval loss: ...`). If loss stays near 8 or refuses to drop below ~6, verify `LR` and confirm you are using the tokenizer trained in recipe `00`.

At the end, `scripts/pretrain_lm.py` prints `Eval perplexity` on the held-out TinyStories split (skipped for streaming `openwebtext`, which has no fixed validation split) along with three short continuations. At 1,000 steps of `gpt-10m`, samples read like short TinyStories fragments; coherent multi-sentence stories generally appear around `gpt-25m` trained for 3,000+ steps.
