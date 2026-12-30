# Expected signals

This step writes a single JSON file to `checkpoints/local_training/tokenizer.json` (or your `TOKENIZER` path) and prints three lines to check before moving on.

`Corpus: ... chars from ...` confirms the dataset loaded. An empty or missing corpus usually means the Hugging Face download failed or left a stale lock file under `.cache/huggingface/`.

`Saved ... (vocab=N)` reports the realized vocabulary size. With 4,096 tokens on 5,000 TinyStories rows, BPE normally reaches 4,096. On much larger targets over the same small slice, BPE can stop short once no mergeable pairs remain; raise `NUM_TEXTS` if you want the full target vocabulary.

The last line encodes and decodes a fixed test sentence and raises a `RuntimeError` if roundtrip decoding fails. The one exception is `TOKENIZER_TYPE=wordpiece`, which prints `decodes as "..."` instead of `roundtrip OK` because WordPiece splits on whitespace and does not preserve exact spacing on decode.
