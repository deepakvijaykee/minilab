# Expected signals

Output saves to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>` (default `checkpoints/imported/smollm2-135m-simpo/step_50`), with `run_metrics.json` in both that directory and its parent save root. Reference-based methods (`dpo`, `ipo`, `kto`) also save `ref_path.txt`.

Switching from `simpo` to `dpo`, `ipo`, or `kto` loads a frozen copy of the SFT weights under `torch.no_grad()` and prints `Frozen reference:` at startup. Check `peak CUDA memory` in `run_metrics.json` before raising `BATCH_SIZE` or moving up to `smollm2-360m`.

Fifty steps at `BATCH_SIZE=1` over 200 pairs mainly verifies finite loss, clean checkpoint saving, and compatibility with imported weights. For real preference gains, train SFT longer in recipe `03` and scale up `MAX_STEPS` and `MAX_EXAMPLES` here. If SimPO loss climbs steadily or end-of-run generations degrade into repetition, lower `LR` or train the SFT starting checkpoint further before retrying.
