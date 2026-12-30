# Sample output

```text
Corpus: 4,712,083 chars from 5000 TinyStories rows
merge 500/3840: (..., ...) -> '...' (freq=...)
...
merge 3500/3840: (..., ...) -> '...' (freq=...)
Saved checkpoints/local_training/tokenizer.json (vocab=4096)
  "Once upon a time there was a little girl named Lily." -> 14 tokens, roundtrip OK
```

The exact character count, merge progress lines, and token count vary
with the dataset slice and the tokenizer family (`character` and `byte`
skip merge lines). The shape of the three summary lines is what matters
for sanity. WordPiece is the only family whose third line
differs: it prints `decodes as "..."` in place of `roundtrip OK`, since
its detokenizer is not built to invert the encoder exactly.
