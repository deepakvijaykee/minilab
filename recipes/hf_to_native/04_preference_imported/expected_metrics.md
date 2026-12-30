# Expected signals

Checkpoints write to `checkpoints/imported/<model>-<algorithm>/step_<MAX_STEPS>/` (default `checkpoints/imported/smollm2-135m-simpo/step_50`), with `run_metrics.json` saved both inside the step folder and at its parent save root. Methods using a reference policy $\pi_{\mathrm{ref}}$ (`dpo`, `ipo`, `kto`) also save `ref_path.txt`.

Switching from `simpo` to `dpo`, `ipo`, or `kto` loads a frozen copy of `SFT_CHECKPOINT` under `torch.no_grad()` and prints `Frozen reference:` at startup. Model weights in GPU memory roughly double (without doubling backprop activations), so check `peak CUDA memory` in `run_metrics.json` before increasing `BATCH_SIZE` or moving to `smollm2-360m`.

Fifty steps at `BATCH_SIZE=1` over 200 pairs serves as a sanity check that loss stays finite and imported checkpoints train cleanly while staying close to SFT. For real preference gains, train SFT longer in stage 03 and raise `MAX_STEPS` and `MAX_EXAMPLES` here. If SimPO loss climbs steadily or outputs collapse into repetition, lower `LR` or train the stage 03 SFT checkpoint longer before retrying.
