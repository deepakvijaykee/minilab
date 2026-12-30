# Expected signals

For each available checkpoint, `scripts/evaluate.py` prints:

- `Loaded <path> (<model_name>) on <device> (<N> params)`
- `<dataset> validation perplexity: <ppl>` (plus `text8 validation bits/char` on `text8`, which requires a character or byte tokenizer)
- `Distinct-1`, `Distinct-2`, `Distinct-3`, and `Self-BLEU-4` over `NUM_SAMPLES` generations
- Five truncated continuations under `--- Samples ---`

Compare the four stages side by side across `base -> sft -> preference -> grpo`:

- **TinyStories perplexity usually rises after SFT and preference tuning.** That is expected domain shift: Alpaca, HH-RLHF, and GSM8K move the model away from TinyStories prose.
- **`Distinct-N` drops and `Self-BLEU-4` rises through SFT and preference tuning** as the output distribution narrows onto specific response templates. Preference tuning usually narrows diversity most sharply because it explicitly penalizes rejected continuations. After a short default GRPO run (100 steps), diversity usually stays close to SFT; a well-behaved longer RLVR run can partially restore diversity since the verifier rewards any valid derivation rather than one canonical phrasing.
- **Mode collapse shows up as `Distinct-N` near 0, `Self-BLEU-4` near 1, and identical repeated samples.** Under DPO, that usually means `beta` is too small (weak KL pull to the SFT reference), `LR` is too high, or the preference run overfit a small slice.

Lines such as `Skipping grpo: missing checkpoints/local_training/grpo/step_100` simply mark stages that have not been run yet or were saved under custom paths.
