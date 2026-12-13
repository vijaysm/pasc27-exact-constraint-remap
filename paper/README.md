# Manuscript snapshot

`main.pdf` and `main.tex` are the manuscript as submitted to PASC '27 (ACM `sigconf`, acmart v2.16), with
`refs.bib` and the figures it includes. Build with `latexmk -pdf main.tex`.

`make_figures.py ../zeroshot figures` regenerates `figures/fig_masked.pdf` from the zero-shot results.
`make_vortex_compare.py` draws `figures/vortex_compare.pdf` (Fig. 2): it runs `../zeroshot/exp_masked.py` for level 0
and the vortex only, checks its metrics against `results_masked_globe_L0.json`, and needs `global-land-mask`.
`make_masked_vortex.py` draws the earlier three-panel `figures/masked_vortex.pdf`, which the manuscript does not include.
