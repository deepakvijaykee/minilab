# Expected signals

Stage 00 writes one file (`checkpoints/local_training/tokenizer.json`, or your `TOKENIZER` path) and prints three sanity checks:

- `Corpus: <N> chars from <N> TinyStories rows` confirms the dataset loaded. An empty corpus usually points to a failed Hugging Face download or a stale lock file under `.cache/huggingface/`.
- `Saved <path> (vocab=<N>)` reports the final vocabulary size. With 4,096 tokens on 5,000 TinyStories rows, BPE normally hits the target cleanly. On much larger targets over the same small slice, BPE stops early once no mergeable pairs remain; increase `NUM_TEXTS` if you want the full vocabulary.
- `"Once upon a time there was a little girl named Lily." -> <N> tokens, roundtrip OK` checks encode/decode consistency and raises a `RuntimeError` on mismatch. `wordpiece` is the one exception: because it splits on whitespace and cannot invert spacing exactly, it prints `decodes as "..."` instead of `roundtrip OK`.
