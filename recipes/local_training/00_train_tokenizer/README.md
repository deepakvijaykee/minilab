# 00 Train tokenizer

This recipe trains a small BPE tokenizer on TinyStories. Every downstream
recipe in `local_training/` loads the resulting `tokenizer.json`, so the
choice made here propagates through pretraining, SFT, preference
optimization, and RLVR. Vocabulary size is the only meaningful decision
the recipe exposes, but it is consequential: the token embedding and
output projection are the main lever on total parameter count as the
vocabulary grows.

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
```

By default the recipe builds a 4096-token BPE vocabulary over 5000
TinyStories rows and writes the result to
`checkpoints/local_training/tokenizer.json`. Downstream recipes read that
path unless `TOKENIZER` is overridden.

The 4k choice is what keeps `gpt-10m` at 7.34M parameters; the preset
name is nominal, and the realized count depends on the vocabulary. At
`dim=256`, the weight-tied embedding table takes about 1.05M parameters
at 4,096 tokens, and the transformer blocks account for the remaining
6.29M. Pushing the vocabulary up to 16,384 grows the embedding table to
about 4.19M parameters, moving `gpt-10m` to 10.49M total. If you raise
`VOCAB_SIZE`, raise `NUM_TEXTS` as well so BPE has enough text to learn
the extra merges. The preset table in the root README covers that range.

You can also switch `TOKENIZER_TYPE` (`bpe`, `unigram`, `wordpiece`, or
`character`) or `DATASET` (`tinystories`, `wikitext`, `openwebtext`, or
`text8` with `NUM_TEXTS=0`). For the fixed byte tokenizer, call
`python scripts/train_tokenizer.py --type byte --save checkpoints/local_training/tokenizer.json`
directly, since `byte` rejects `--dataset` and `--num-texts`.
