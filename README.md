# explain, explain, explain

this paper asks a simple question: when an explainer perturbs your model's input to generate an attribution map, is the model even calibrated under those perturbations? if not, the explanation might look sharp and convincing but be completely wrong.

we formalise this as a transparency audit protocol and test it on eeg-based brain-computer interfaces using the bci competition iv 2a dataset. the audit checks whether uncertainty and explanation faithfulness move together (they should), flags trials where the model is uncertain but the explanation is overconfident, and introduces an abstain-to-explain control that withholds attributions when the model can't be trusted.

main findings: deep ensembles give the most audit-compliant explanations, band mismatch is the sneakiest failure mode, and the abstain policy measurably improves the quality of retained explanations.

accepted to xtai 2026 (aisb convention, university of sussex, 1–2 july 2026).

## reproducibility

- dataset: bci competition iv 2a (public)
- seeds: 42–46, fixed across all runs
- all hyperparameters are in section 5 of the paper
- each run logs `config.yaml`, `manifest.json`, training logs, and per-trial alignment breakdowns
- `scripts/generate_xtai_figures.py` reproduces all figures from the logged results
