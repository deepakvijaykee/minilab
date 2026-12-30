# Expected signals

Checkpoints save to `checkpoints/local_training/sft/step_<MAX_STEPS>/`, with `run_metrics.json` written both there and at `checkpoints/local_training/sft/run_metrics.json`.

SFT loss drops quickly over the first 100–200 steps as the model adapts to Alpaca's response format, then flattens out. Periodic validation is off in `scripts/sft.py`.

At the end of the run, the script samples answers to three prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`). On a 7.3M TinyStories base, expect answer-shaped replies that are still factually wrong: the model picks up Q&A formatting easily, while factual accuracy requires pretraining capacity and data this tiny base never saw.

If generations still read like TinyStories narration ("Once upon a time there was a little dog...") instead of attempted answers, check that `BASE_CHECKPOINT` resolved to the pretrained checkpoint from stage 01 and that `MAX_STEPS` or `LR` were not reduced too far.
