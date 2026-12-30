# Expected signals

## Saved artifacts and startup checks

Checkpoints write to `checkpoints/local_training/preference_<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` saved both inside the step folder and at its parent save root. Methods that use a reference policy (`dpo`, `ipo`, `kto`) also write `ref_path.txt` so `--resume-from` restores the same $\pi_{\mathrm{ref}}$.

At startup, `dpo`, `ipo`, and `kto` print both `Trainable:` and `Frozen reference:`, while reference-free methods print only `Trainable:`. Under `kto`, the reported example count is `2 * MAX_EXAMPLES` because every pair splits into two binary rows.

## Reading the preference loss and samples

DPO minimizes

```math
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right],
```

where $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic sigmoid. Because $\pi_\theta = \pi_{\mathrm{ref}}$ at step 0, the log-ratio difference starts at `0`, giving $-\log \sigma(0) = \ln 2 \approx 0.693$. Step-to-step noise is normal at `BATCH_SIZE=2`; read the trend over 50–100 steps. In DPO, IPO, and KTO, $\beta$ controls the KL penalty toward $\pi_{\mathrm{ref}}$: larger $\beta$ keeps $\pi_\theta$ closer to SFT, whereas smaller $\beta$ allows larger drift and makes repetition or collapse more likely on small datasets.

After training, `scripts/preference.py` samples from three prompts (`What makes a good friend?`, `How do I learn to cook?`, `Tell me about dogs.`) chosen to differ from stage 02's prompts. On a 7.3M TinyStories base over 300 steps, use this run as a sanity check that preference training and $\pi_{\mathrm{ref}}$ handling work cleanly; move to `gpt-25m` or an imported pretrained model in `recipes/hf_to_native/` when evaluating qualitative preference gains.
