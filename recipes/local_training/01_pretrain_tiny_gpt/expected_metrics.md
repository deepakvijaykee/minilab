# Expected signals

## Saved checkpoint artifacts

`checkpoints/local_training/lm/step_<MAX_STEPS>/` contains:

- `model.pt`, `config.json`, `model_type.txt`: weights, validated `GPTConfig`, and family marker (`GPT`).
- `trainer_state.pt`: optimizer, scheduler, GradScaler, dataloader, and RNG state for exact `--resume-from`.
- `run_meta.json`: training configuration and tokenizer hash verified on resume and downstream loads.
- `run_metrics.json`: wall time, throughput, and CUDA peak memory (also copied to `checkpoints/local_training/lm/run_metrics.json`).

## Reading the training curve

If the upfront `estimate_vram.py` check exceeds your GPU budget, lower `BATCH_SIZE` or `SEQ_LEN` before training begins.

With a 4,096-token vocabulary, uniform next-token prediction starts at cross-entropy `ln(4096) ≈ 8.32` nats. Loss falls steeply over the first few hundred steps as the model learns token frequencies and local syntax, typically ending well below 5–6 by step 1,000. The `tqdm` bar refreshes loss and learning rate every 100 steps, and validation runs every 500 steps (`step 500 eval loss: ...`, `step 1000 eval loss: ...`). If loss stays near 8 or refuses to drop below ~6, verify `LR` and confirm you passed the matching `tokenizer.json` from stage 00.

At the end of the run, `scripts/pretrain_lm.py` prints `Eval perplexity` on the held-out TinyStories split (skipped for streaming `openwebtext`, which has no fixed validation split) followed by three short continuations. Expect locally fluent fragments at 1,000 steps of `gpt-10m`. Coherent story arcs typically appear around `gpt-25m` at 3,000 or more steps.
