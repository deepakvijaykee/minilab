# 00 Train tokenizer

Every model in `recipes/local_training/` shares one vocabulary trained here and saved to `checkpoints/local_training/tokenizer.json`. Downstream trainers hash this file into `run_meta.json` and refuse to resume or fine-tune a checkpoint under a mismatched tokenizer, so treat stage 00 as the fixed interface for the entire run.

```bash
bash recipes/local_training/00_train_tokenizer/run.sh
```

## Why vocabulary size matters at laptop scale

Defaults are `TOKENIZER_TYPE=bpe`, `DATASET=tinystories`, `VOCAB_SIZE=4096`, `NUM_TEXTS=5000`, and `TOKENIZER=checkpoints/local_training/tokenizer.json`.

At small model widths, the embedding matrix claims a surprisingly large share of total parameters even when input embeddings and `lm_head` share weights. On `gpt-10m` (`dim=256`, 6 layers), the transformer blocks account for 6.29M parameters; a 4,096-token vocabulary adds ~1.05M parameters (7.34M total), whereas a 16,384-token vocabulary expands the embedding table to ~4.19M (10.49M total). Keeping the default at 4k concentrates most of the parameter budget inside attention and FFN layers while keeping sequence compression decent on TinyStories.

If you increase `VOCAB_SIZE`, raise `NUM_TEXTS` alongside it so BPE sees enough distinct frequent pairs to populate the larger vocabulary:

```bash
VOCAB_SIZE=8192 NUM_TEXTS=15000 bash recipes/local_training/00_train_tokenizer/run.sh
```

## Swapping tokenizer families or corpora

`TOKENIZER_TYPE` accepts `bpe`, `unigram`, `wordpiece`, or `character`, and `DATASET` accepts `tinystories`, `wikitext`, `openwebtext`, or `text8` (pass `NUM_TEXTS=0` for `text8`). For the fixed 256-token UTF-8 byte tokenizer, invoke `scripts/train_tokenizer.py` directly because `byte` rejects `--dataset` and `--num-texts`:

```bash
python scripts/train_tokenizer.py --type byte --save checkpoints/local_training/tokenizer.json
```
