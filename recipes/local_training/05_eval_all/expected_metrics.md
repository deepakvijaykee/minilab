# Expected signals

For each checkpoint found on disk, `scripts/evaluate.py` prints model metadata and validation perplexity over up to 2,000 examples of `DATASET` (for `DATASET=text8`, it requires a character or byte tokenizer and also reports `bits/char`). It then generates `NUM_SAMPLES` continuations from five fixed prompts, prints `Distinct-1`, `Distinct-2`, `Distinct-3`, and `Self-BLEU-4`, and shows the first five samples.

`tinystories` validation perplexity usually rises after SFT and again after preference tuning. That is normal domain shift: Alpaca, HH-RLHF, and GSM8K pull the distribution away from TinyStories prose.

`Distinct-N` typically decreases and `Self-BLEU-4` increases after SFT and preference tuning as the output distribution narrows. After the short default GRPO run (`100` steps), both metrics generally stay close to the SFT checkpoint. With only `NUM_SAMPLES=10`, differences of a few hundredths are sampling noise; raise `NUM_SAMPLES=50` for tighter comparisons.

If `Distinct-N` drops near `0`, `Self-BLEU-4` climbs toward `1`, and the five samples repeat the same boilerplate string, the policy has collapsed. Under DPO, that usually points to `beta` being too small (weak KL constraint to the SFT reference), a learning rate that is too high, or overtraining on a small preference slice.

Lines like `Skipping grpo: missing checkpoints/local_training/grpo/step_100` simply indicate stages that have not been run yet or were saved under custom paths.
