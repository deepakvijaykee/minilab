# Expected signals

Output saves to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>/` (default `checkpoints/imported/smollm2-135m-simpo/step_50`), with `run_metrics.json` in both that directory and its parent save root. Reference-based methods (`dpo`, `ipo`, `kto`) also save `ref_path.txt`.

Switching from `simpo` to `dpo`, `ipo`, or `kto` loads a frozen copy of the SFT weights under `torch.no_grad()` and prints `Frozen reference:` at startup. Resident weights roughly double (without doubling backprop activations), so check `peak CUDA memory` in `run_metrics.json` before raising `BATCH_SIZE` or moving to `smollm2-360m`.

Fifty steps at `BATCH_SIZE=1` over 200 pairs mainly checks that the preference loss stays finite and the trainer handles imported weights cleanly. For real preference gains, train SFT longer in stage 03 and increase `MAX_STEPS` and `MAX_EXAMPLES` here. If SimPO loss climbs steadily or samples degrade into repetition, lower `LR` or train the SFT starting checkpoint further first.
