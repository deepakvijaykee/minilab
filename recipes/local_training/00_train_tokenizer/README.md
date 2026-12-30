# 00 Train tokenizer

Trains a 4,096-token byte-level BPE tokenizer on TinyStories and saves it to `checkpoints/local_training/tokenizer.json`. Every later recipe in `recipes/local_training/` loads this file and verifies its hash against saved checkpoints, so train the tokenizer first and keep it fixed across a run.

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
```

The defaults are `TOKENIZER_TYPE=bpe`, `DATASET=tinystories`, `VOCAB_SIZE=4096`, and `NUM_TEXTS=5000`. Keeping the vocabulary at 4,096 tokens keeps the weight-tied embedding table modest on `gpt-10m`: at `dim=256`, 4,096 tokens take ~1.05M of the 7.34M total parameters, whereas 16,384 tokens grow the embedding table to ~4.19M (10.49M total). If you increase `VOCAB_SIZE`, raise `NUM_TEXTS` as well so BPE has enough text to learn the extra merges:

```bash
VOCAB_SIZE=8192 NUM_TEXTS=15000 bash recipes/local_training/00_train_tokenizer/run.sh
```

You can also switch `TOKENIZER_TYPE` (`bpe`, `unigram`, `wordpiece`, or `character`), change `DATASET` (`tinystories`, `wikitext`, `openwebtext`, or `text8` with `NUM_TEXTS=0`), or override `TOKENIZER` to change the output path. (For the fixed byte tokenizer, call `python scripts/train_tokenizer.py --type byte --save checkpoints/local_training/tokenizer.json` directly, since `byte` rejects `--dataset` and `--num-texts`.)
