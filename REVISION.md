# Branch `revision-1`: drafts for a PASC27 revision

`main` holds the submitted version (release 562853c). This branch holds changes prepared in response to a
pre-review critique; nothing here is submitted.

## 1. Conservation of 2A and 2B on the finer LL->Vor pair

Sec. 5.4 reports relative integral errors of 2A and 2B up to 1e-7 on ll180s-vor7 and roundoff on ll90-vor6.
`checks/diagnose_projection.py` rebuilds the 2A and 2B weights of replicate 0 as `zeroshot/evalcore.py` does
and repeats the projection (testbed_a/prototype/design2.py, `Cand.project`) three ways.
Results (`checks/diagnose_projection_<pair>_s0.json`), Y_2^2 relative integral error:

| pair | map | shipped LSQR (iter_lim 20,000) | LSQR, iter_lim 200,000 | direct solve |
|---|---|---|---|---|
| ll90-vor6 | 2A | 2.8e-16 (istop 1, 2346 it, cond 9.1e6) | same | 4.2e-16 |
| ll90-vor6 | 2B | 7.1e-16 (istop 1, 2323 it, cond 9.0e6) | same | 9.9e-16 |
| ll180s-vor7 | 2A | 2.5e-8 (istop 3, 3490 it, cond 1.0e8) | same | 1.8e-15 |
| ll180s-vor7 | 2B | 8.7e-9 (istop 3, 3334 it, cond 1.0e8) | same | 2.1e-15 |

Archived values for the same case (zeroshot/perlmutter/batch1/results_topology_ll180s-vor7.json, Y_2^2, s0):
2.4e-8 (2A) and 6.5e-9 (2B); the maximum over fields and replicates is 9.5e-8.

LSQR stopped with istop = 3: its condition estimate reached SciPy's default `conlim` = 1e8. It did not reach the
iteration limit or the 1e-15 tolerances. The finer pair has smaller polar source cells relative to the target cells
(the paper reports smallest source to target area ratios falling from 3.5% to 1.8% under refinement). LSQR's
condition estimate rose from 9e6 on ll90-vor6 to the 1e8 limit on ll180s-vor7; that the small polar cells cause
this rise is a hypothesis, not tested here. A direct minimum-norm solve of the same constraints (sparse LU of C_r C_r^T, one redundant constraint
dropped; 38 s to factor, 228,641 rows) restores roundoff. The shipped pipeline is unchanged on this branch.

## 2. Manuscript (paper/main.tex)

- Abstract rewritten: the guarantee result and the accuracy result are stated separately; the matched-cost
  shallow-water result is stated; the untrained-weight control (G0) is stated as more accurate on unseen meshes for
  the smooth field, as in Sec. 5.2; the bare "The answer is yes" is removed. 244 words (250 with hyphenated words
  split).
- Sec. 5.4: the 1e-7 sentence now gives the cause and the direct-solve result.
- Build: body ends on page 10, references from page 11, no overfull boxes.
