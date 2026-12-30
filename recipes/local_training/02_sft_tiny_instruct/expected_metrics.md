# Expected signals

The checkpoint saves to `checkpoints/local_training/sft/step_<MAX_STEPS>`, with `run_metrics.json` written both there and at `checkpoints/local_training/sft/run_metrics.json`.

SFT loss normally drops quickly during the first 100 to 200 steps as the model adapts to Alpaca's response formatting, then levels off. (Periodic validation is disabled in `scripts/sft.py`.)

At the end of the run, `scripts/sft.py` generates answers for three fixed prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`). On a 7.3M TinyStories base, expect answer-shaped replies that are still factually wrong: the base model never learned world facts during pretraining, so response formatting converges well before factual accuracy.

If the outputs still read like TinyStories narration ("Once upon a time there was a little dog...") instead of attempted answers, check that `BASE_CHECKPOINT` points to a trained checkpoint from recipe `01` and that `MAX_STEPS` or `LR` were not reduced too far.
