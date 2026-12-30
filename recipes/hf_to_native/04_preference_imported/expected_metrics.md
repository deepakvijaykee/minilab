# Expected signals

Checkpoints write to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>/` (default `checkpoints/imported/smollm2-135m-simpo/step_50`), with `run_metrics.json` saved both inside the step folder and at its parent save root. Reference-anchored methods (`dpo`, `ipo`, `kto`) also write `ref_path.txt`.

Switching from `simpo` to `dpo`, `ipo`, or `kto` loads a frozen copy of `SFT_CHECKPOINT` under `torch.no_grad()` and prints `Frozen reference:` at startup. Resident model weights roughly double (without doubling backprop activations), so consult `peak CUDA memory` in `run_metrics.json` before raising `BATCH_SIZE` or moving to `smollm2-360m`.

Fifty steps at `BATCH_SIZE=1` over 200 pairs verifies finite loss, clean optimizer allocation, and checkpoint compatibility on imported weights while keeping the policy close to SFT. For measurable preference shifts, train SFT longer in stage 03 and scale up `MAX_STEPS` and `MAX_EXAMPLES` here. If SimPO loss climbs steadily or samples collapse into repetition, lower `LR` or train the stage 03 SFT checkpoint further before retrying.
