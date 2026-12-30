# 00 Train tokenizer

Trains a 4,096-token byte-level BPE tokenizer on 5,000 TinyStories rows and saves it to `checkpoints/local_training/tokenizer.json`. Every later stage loads this file and checks its hash against saved checkpoints, so keep the tokenizer fixed across a pipeline run.

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
```

## Defaults and overrides

Defaults are `TOKENIZER_TYPE=bpe`, `DATASET=tinystories`, `VOCAB_SIZE=4096`, `NUM_TEXTS=5000`, and `TOKENIZER=checkpoints/local_training/tokenizer.json`.

Vocabulary size directly sets the size of the weight-tied embedding table. At `gpt-10m` width (`dim=256`), 4,096 tokens take ~1.05M parameters out of 7.34M total, whereas 16,384 tokens grow the embedding table to ~4.19M (10.49M total). If you raise `VOCAB_SIZE`, raise `NUM_TEXTS` as well so BPE has enough text to learn the extra merges:

```bash
VOCAB_SIZE=8192 NUM_TEXTS=15000 bash recipes/local_training/00_train_tokenizer/run.sh
```

`TOKENIZER_TYPE` accepts `bpe`, `unigram`, `wordpiece`, or `character`, and `DATASET` accepts `tinystories`, `wikitext`, `openwebtext`, or `text8` (pass `NUM_TEXTS=0` for `text8`). To build the fixed UTF-8 byte tokenizer, call the script directly because `byte` rejects `--dataset` and `--num-texts`:

```bash
python scripts/train_tokenizer.py --type byte --save checkpoints/local_training/tokenizer.json
```
