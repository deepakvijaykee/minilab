# Expected signals

Checkpoints save to `checkpoints/local_training/sft/step_<MAX_STEPS>/`, with `run_metrics.json` written both inside the step folder and at `checkpoints/local_training/sft/run_metrics.json`. Periodic validation is off in `scripts/sft.py`.

SFT loss normally drops quickly during the first 100–200 steps as the model learns Alpaca's prompt-response format, then levels off.

At the end of training, `scripts/sft.py` samples replies to three factual prompts (`Give three tips for staying healthy.`, `What is the capital of France?`, and `Explain gravity.`). On a 7.3M TinyStories base, expect replies that follow a question-and-answer format even though the facts are wrong: instruction formatting converges long before world knowledge at this scale.

If completions still continue like TinyStories prose ("Once upon a time there was a little dog...") instead of trying to answer the prompt, confirm that `BASE_CHECKPOINT` resolved to the pretrained checkpoint from stage 01 and that `MAX_STEPS` or `LR` were not reduced too far.
