# Sample output

```text
Corpus: 4,712,083 chars from 5000 TinyStories rows
merge 500/3840: (..., ...) -> '...' (freq=...)
...
merge 3500/3840: (..., ...) -> '...' (freq=...)
Saved checkpoints/local_training/tokenizer.json (vocab=4096)
  "Once upon a time there was a little girl named Lily." -> 14 tokens, roundtrip OK
```

Character counts, merge lines, and token count vary with the dataset slice and tokenizer family. `character` and `byte` skip merge progress lines, and `wordpiece` prints `decodes as "..."` on the final line.
