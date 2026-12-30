# Expected signals

Checkpoints save to `checkpoints/local_training/sft/step_<MAX_STEPS>/`, with `run_metrics.json` written both inside the step folder and at `checkpoints/local_training/sft/run_metrics.json`. Periodic validation is disabled in `scripts/sft.py`.

SFT loss typically falls rapidly over the first 100–200 steps as the output distribution reweights toward Alpaca's response template, then flattens into slower refinement of rare tokens.

At the end of training, `scripts/sft.py` samples responses to three fixed factual prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`). On a 7.3M TinyStories base, expect answer-shaped replies that are still factually inaccurate: format converges far ahead of factual recall at this capacity.

The failure mode to watch for is base-corpus bleed-through. If replies still read like TinyStories narration ("Once upon a time there was a little dog...") instead of attempted answers, confirm that `BASE_CHECKPOINT` resolved to the pretrained checkpoint from stage 01 and that `MAX_STEPS` or `LR` were not scaled down too aggressively.
