# Expected signals

For each checkpoint present on disk, `scripts/evaluate.py` prints:

- `Loaded <path> (<model_name>) on <device> (<N> params)`
- `<dataset> validation perplexity: <ppl>` (plus `text8 validation bits/char` on `text8`, which requires a character or byte tokenizer)
- `Distinct-1`, `Distinct-2`, `Distinct-3`, and `Self-BLEU-4` across `NUM_SAMPLES` completions
- Five truncated samples under `--- Samples ---`

Compare all four blocks across `base -> sft -> preference -> grpo`:

- **TinyStories perplexity rises after SFT and again after preference fine-tuning.** This is normal domain shift: the validation split stays TinyStories while Alpaca, HH-RLHF, and GSM8K move the model toward instruction and math text.
- **`Distinct-N` drops and `Self-BLEU-4` rises through SFT and preference fine-tuning.** Each stage narrows generation diversity toward preferred response styles, with preference fine-tuning narrowing it most sharply because it explicitly lowers the probability of rejected completions $y_l$. Under the short 100-step default GRPO run, diversity stays close to SFT; under longer RLVR runs, diversity can partially recover since the verifier rewards any valid derivation leading to the right answer.
- **Collapse shows up as `Distinct-N` near 0, `Self-BLEU-4` near 1, and identical repeated samples.** Under DPO, that usually points to $\beta$ being too small (weak KL penalty toward $\pi_{\mathrm{ref}}$), `LR` being too high, or overfitting a small preference slice.

Lines like `Skipping grpo: missing checkpoints/local_training/grpo/step_100` simply mark stages that have not been run yet or were saved under custom paths.
