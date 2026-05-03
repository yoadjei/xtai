# Explain, Explain, Explain: Uncertainty–Explanation Alignment for EEG Models Under Artefact and Explainer Perturbations

XTAI 2026 — Explainability and Transparency in AI Symposium  
AISB Convention 2026, University of Sussex, 1–2 July 2026

## Folder Structure

```
xtai/
├── paper.tex              # main manuscript
├── references.bib         # bibliography
├── AISB.bst               # bibliography style
├── turing2012.cls         # document class
├── figures/               # all figures (PDF, vector)
│   ├── fig1_pipeline.pdf
│   ├── fig2_ece_severity.pdf
│   ├── fig3_nll_severity.pdf
│   ├── fig4_alignment.pdf
│   ├── fig5_abstain.pdf
│   └── fig6_qualitative.pdf
└── scripts/
    └── generate_xtai_figures.py   # reproduces all figures from logged results
```

## Compiling

```bash
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

## Reproducibility

- Dataset: BCI Competition IV 2a (public, open-access)
- Seeds: 42–46 (fixed; results stable across seeds)
- All hyperparameters documented in Section 5 of the paper
- Per-run artefacts: `config.yaml`, `manifest.json`, `train_log.csv`, `test_metrics.json`, `alignment_breakdown.json`
- Full codebase and replication instructions released with camera-ready version

## Citation

If you use this work, please cite the paper as published in the AISB Convention 2026 proceedings.
