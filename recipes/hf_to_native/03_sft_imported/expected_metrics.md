# Expected signals

The checkpoint saves to `checkpoints/imported/<model>-sft/step_<MAX_STEPS>` (default `step_100`) with `model.pt`, `config.json`, `model_type.txt`, `trainer_state.pt`, `run_meta.json`, and `run_metrics.json`. A copy of `run_metrics.json` is also written to `checkpoints/imported/<model>-sft/run_metrics.json`, recording CUDA peak memory on GPU runs. The tokenizer remains at `checkpoints/imported/<model>/tokenizer.json` and is referenced there by later stages.

Because SmolLM2-135M is already pretrained on general text, SFT loss starts much lower than on `gpt-10m` and moves gradually. If loss spikes sharply between updates, lower `LR`.

At the end of training, `scripts/sft.py` runs the same three Alpaca prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`) used in the local-training track. At 100 steps with `BATCH_SIZE=1`, expect light formatting polish on top of the base model's outputs; raise `MAX_STEPS` and `MAX_EXAMPLES` when you want a stronger instruction-tuned checkpoint.
