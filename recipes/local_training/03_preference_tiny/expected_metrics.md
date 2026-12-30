# Expected signals

## Saved artifacts and startup checks

Checkpoints write to `checkpoints/local_training/preference_<algorithm>/step_<MAX_STEPS>/`, with `run_metrics.json` saved both inside the step folder and at its parent save root. Methods that use a reference policy (`dpo`, `ipo`, `kto`) also write `ref_path.txt` so `--resume-from` restores the same frozen reference.

At startup, `dpo`, `ipo`, and `kto` print both `Trainable:` and `Frozen reference:`, while reference-free methods print only `Trainable:`. Under `kto`, the reported example count is `2 * MAX_EXAMPLES` because every preference pair splits into two binary rows.

## Reading the preference loss and samples

Given a prompt $x$, a chosen completion $y_w$, and a rejected completion $y_l$, DPO trains the policy $\pi_\theta$ against the frozen SFT reference policy $\pi_{\mathrm{ref}}$ with KL penalty coefficient $\beta$ (`BETA`):

```math
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right],
```

where $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic sigmoid. Because $\pi_\theta$ starts equal to $\pi_{\mathrm{ref}}$ at step 0, both log-ratios start at `0`, giving initial loss $-\log \sigma(0) = \ln 2 \approx 0.693$. Step-to-step noise is normal at `BATCH_SIZE=2`, so judge convergence over 50 to 100 steps. In DPO, IPO, and KTO, larger $\beta$ keeps $\pi_\theta$ closer to the SFT reference, whereas smaller $\beta$ allows larger drift and makes repetition or collapse more likely on small datasets.

After training, `scripts/preference.py` samples from three prompts (`What makes a good friend?`, `How do I learn to cook?`, `Tell me about dogs.`) chosen to differ from stage 02. On a 7.3M TinyStories base over 300 steps, treat this run as a sanity check that preference training and reference-checkpoint handling work cleanly. Move to `gpt-25m` or an imported pretrained model in `recipes/hf_to_native/` when evaluating qualitative preference gains.
