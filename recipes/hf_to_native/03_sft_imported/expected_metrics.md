# Expected signals

## Saved files

The final checkpoint lands at `checkpoints/imported/<model>-sft/step_<MAX_STEPS>/` (default `step_100`) and holds `model.pt`, `config.json`, `model_type.txt`, `trainer_state.pt`, `run_meta.json`, and `run_metrics.json`. A copy of `run_metrics.json` is also written to `checkpoints/imported/<model>-sft/run_metrics.json`, recording peak CUDA allocator memory on GPU runs. The tokenizer remains at `checkpoints/imported/<model>/tokenizer.json` and is referenced there by stages 04 and 05.

## Reading loss and samples

Because SmolLM2-135M already models general English fluently, SFT loss starts far lower than on `gpt-10m` and moves gently as the policy adapts to Alpaca's response format. A sudden sharp jump in loss usually indicates that `LR` is too high and early pretrained representations are being disturbed.

At the end of the run, `scripts/sft.py` evaluates the same three prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`) used in the local-training track so both tracks can be compared directly. At 100 steps with `BATCH_SIZE=1`, expect light instruction polish on top of base fluency; increase `MAX_STEPS` and `MAX_EXAMPLES` when training a stronger instruction checkpoint.
