# Expected signals

## Saved files

The final checkpoint saves to `checkpoints/imported/<model>-sft/step_<MAX_STEPS>/` (default `step_100`) and holds `model.pt`, `config.json`, `model_type.txt`, `trainer_state.pt`, `run_meta.json`, and `run_metrics.json`. A copy of `run_metrics.json` is also written to `checkpoints/imported/<model>-sft/run_metrics.json`, recording peak CUDA memory on GPU runs. The tokenizer stays at `checkpoints/imported/<model>/tokenizer.json` and is referenced there by stages 04 and 05.

## Reading loss and samples

Because SmolLM2-135M already models general English well, SFT loss starts much lower than on `gpt-10m` and drops gradually as the model adapts to Alpaca's prompt-response format. A sharp jump in loss usually means `LR` is too high and pretrained weights are degrading.

At the end of the run, `scripts/sft.py` runs the same three prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`) used in the local-training track so both tracks can be compared directly. At 100 steps with `BATCH_SIZE=1`, expect light formatting polish on top of base fluency. Raise `MAX_STEPS` and `MAX_EXAMPLES` for a stronger instruction-tuned checkpoint.
