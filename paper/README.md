# Manuscript snapshot

`main.pdf` and `main.tex` are the manuscript as submitted to PASC '27 (ACM `sigconf`, acmart v2.16), with
`refs.bib` and the figures it includes. Build with `latexmk -pdf main.tex`.

`make_figures.py ../zeroshot figures` regenerates `figures/fig_masked.pdf` from the zero-shot results.
`make_masked_vortex.py` draws `figures/masked_vortex.pdf` (not included in the submitted version); it rebuilds the
level 0 meshes and needs `global-land-mask`.
