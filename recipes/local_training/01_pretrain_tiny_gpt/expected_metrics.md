# Expected signals

## Saved files

`checkpoints/local_training/lm/step_<MAX_STEPS>/` contains:

- `model.pt`, `config.json`, `model_type.txt`: weights, architecture config, and model marker (`GPT`).
- `trainer_state.pt`: optimizer, scheduler, scaler, dataloader, and RNG state for exact `--resume-from`.
- `run_meta.json`: training config and tokenizer hash checked on resume and downstream loads.
- `run_metrics.json`: wall time, throughput, and CUDA peak memory (also copied to `checkpoints/local_training/lm/run_metrics.json`).

## Reading the run

If `estimate_vram.py` exceeds your GPU memory before training starts, reduce `BATCH_SIZE` or `SEQ_LEN` first.

With a 4,096-token vocabulary, initial cross-entropy starts near `ln(4096) ≈ 8.32`. Loss drops rapidly in the first few hundred steps and typically finishes below 5–6 by step 1,000. The progress bar refreshes every 100 steps and validation runs every 500 steps (`step 500 eval loss: ...`, `step 1000 eval loss: ...`). If loss stays stuck near 8 or above 6, check `LR` and confirm you loaded the matching `tokenizer.json` from stage 00.

At the end of training, `scripts/pretrain_lm.py` prints `Eval perplexity` on the held-out TinyStories split (skipped for streaming `openwebtext`, which has no fixed validation split) along with three short continuations. Expect readable fragments at 1,000 steps of `gpt-10m`; story-level coherence usually appears around `gpt-25m` at 3,000+ steps.
