# Expected signals

For each checkpoint present on disk, `scripts/evaluate.py` prints:

- `Loaded <path> (<model_name>) on <device> (<N> params)`
- `<dataset> validation perplexity: <ppl>` (plus `text8 validation bits/char` on `text8`, which requires a character or byte tokenizer)
- `Distinct-1`, `Distinct-2`, `Distinct-3`, and `Self-BLEU-4` across `NUM_SAMPLES` completions
- Five truncated samples under `--- Samples ---`

Read the four blocks as one trajectory across `base -> sft -> preference -> grpo`:

- **TinyStories perplexity rises after SFT and again after preference tuning.** This is expected domain shift: the validation split remains TinyStories while Alpaca, HH-RLHF, and GSM8K pull probability mass toward instruction and math phrasing.
- **`Distinct-N` falls and `Self-BLEU-4` rises through SFT and preference tuning.** Each supervised or preference stage concentrates mass onto narrower response patterns, with preference optimization typically narrowing diversity most sharply because it actively pushes down rejected continuations. Under the short 100-step default GRPO run, diversity stays close to SFT; under a longer healthy RLVR run, diversity can partially recover because the verifier rewards any valid derivation leading to the right answer.
- **Mode collapse shows up immediately as `Distinct-N` near 0, `Self-BLEU-4` near 1, and identical boilerplate samples.** Under DPO, the usual culprits are `beta` set too small (weak KL pull toward SFT), `LR` set too high, or overtraining on a small preference slice.

Lines like `Skipping grpo: missing checkpoints/local_training/grpo/step_100` record stages that have not run yet or were written to custom paths.
