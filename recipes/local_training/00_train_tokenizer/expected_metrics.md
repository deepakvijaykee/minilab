# Expected signals

Stage 00 writes `checkpoints/local_training/tokenizer.json` (or your `TOKENIZER` path) and prints three diagnostic lines that confirm the corpus, vocabulary saturation, and encode/decode integrity:

- `Corpus: <N> chars from <N> TinyStories rows` confirms that the dataset slice loaded cleanly. An empty corpus almost always points to a failed Hugging Face download or a stale lock file under `.cache/huggingface/`.
- `Saved <path> (vocab=<N>)` reports the realized vocabulary size. With `VOCAB_SIZE=4096` on 5,000 TinyStories rows, BPE normally reaches 4,096 cleanly. On larger targets over the same small slice, BPE stops once no pair occurs more than once, so raise `NUM_TEXTS` when you want the full target vocabulary.
- `"Once upon a time there was a little girl named Lily." -> <N> tokens, roundtrip OK` checks that decoding recovers the exact input string and raises a `RuntimeError` if it fails. The one expected exception is `TOKENIZER_TYPE=wordpiece`, which splits on whitespace and cannot invert arbitrary spacing, so it prints `decodes as "..."` instead of `roundtrip OK`.
