# 00 Train tokenizer

Every model in `recipes/local_training/` shares one vocabulary trained here and saved to `checkpoints/local_training/tokenizer.json`. Downstream trainers record a hash of this file in `run_meta.json` and refuse to load a checkpoint with a mismatched tokenizer, so train the tokenizer first and keep it fixed across the run.

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
```

## Vocabulary size and model parameters

Defaults are `TOKENIZER_TYPE=bpe`, `DATASET=tinystories`, `VOCAB_SIZE=4096`, `NUM_TEXTS=5000`, and `TOKENIZER=checkpoints/local_training/tokenizer.json`.

At small model widths, the embedding table takes up a large share of total parameters even when input embeddings and `lm_head` share weights. On `gpt-10m` (`dim=256`, 6 layers), the transformer blocks account for 6.29M parameters. A 4,096-token vocabulary adds roughly 1.05M parameters (7.34M total), whereas a 16,384-token vocabulary expands the embedding table to roughly 4.19M (10.49M total). Keeping the default at 4k leaves most of the parameter budget in attention and feed-forward layers while compressing TinyStories cleanly.

If you raise `VOCAB_SIZE`, raise `NUM_TEXTS` as well so BPE sees enough frequent token pairs to fill the larger vocabulary:

```bash
VOCAB_SIZE=8192 NUM_TEXTS=15000 bash recipes/local_training/00_train_tokenizer/run.sh
```

## Swapping tokenizer families or corpora

`TOKENIZER_TYPE` accepts `bpe`, `unigram`, `wordpiece`, or `character`, and `DATASET` accepts `tinystories`, `wikitext`, `openwebtext`, or `text8` (pass `NUM_TEXTS=0` for `text8`). For the fixed 256-token UTF-8 byte tokenizer, call `scripts/train_tokenizer.py` directly because `byte` rejects `--dataset` and `--num-texts`:

```bash
python scripts/train_tokenizer.py --type byte --save checkpoints/local_training/tokenizer.json
```
