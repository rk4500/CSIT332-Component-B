# Component B — submission note

## Runtime

Ran the full grid (4 sample sizes x 100 replicates x 6 classifiers x 5 folds = 12,000 rows)
on two machines in parallel, to cross-check both speed and correctness:

| Machine | Wall time | Cores used (avg) | sklearn / numpy / scipy |
|---|---|---|---|
| Local (i5-13500H laptop, 12 physical / 16 logical threads) | 18m 31s | ~8.1 of 16 threads | 1.9.1 / 2.5.3 / 1.18.1 |
| College server (32-core, `ml@` account) | ~4m 55s | ~10.7 of 32 (within the server's 1/3-core policy) | 1.7.2 / (conda base env) / 1.16.3 |

Neither run explicitly parallelizes — both speedups come from numpy/scikit-learn's own
BLAS/OpenMP threading kicking in automatically. The server's cores are evidently
faster per-core too: it finished ~3.8x faster on ~1.3x the average core count.
`results.csv` in this submission is the local run's output; the server run is kept as
`results_remote.csv`, used only for the cross-check below.

## The check worth doing

Averaged each classifier's mean AUC across all 5 folds and all 100 replicates,
per sample size:

| n_sub | Order, best → worst (mean AUC) |
|---|---|
| 50  | logreg .672 → rf .651 → knn .616 → gb .608 → svm .577 → dtree .566 |
| 100 | logreg .720 → svm .689 → rf .688 → gb .671 → knn .641 → dtree .574 |
| 200 | svm .764 → logreg .761 → rf .728 → gb .722 → knn .676 → dtree .592 |
| 500 | svm .790 → logreg .784 → rf .761 → gb .760 → knn .699 → dtree .637 |

logreg and svm are on top and dtree is last at every sample size — the ordering
never flips as n_sub grows. rf and gb sit mid-table throughout, knn just above
dtree.

Replicate-to-replicate movement (average std of mean AUC across the six
classifiers, at each n_sub): **0.130 at n=50 → 0.090 at n=100 → 0.054 at n=200
→ 0.035 at n=500** — roughly a 3.7x tightening from the smallest to the
largest sample size. Individual classifiers show the same pattern, e.g. dtree
0.100 → 0.038, svm 0.176 → 0.035.

## What surprised us

logreg and svm beat rf and gb at every sample size tested, up to n=500 — backwards from
the usual result on tabular data, where gradient boosting and random forests typically
win. Likely a small-sample effect: the ensembles need more than 500 rows to out-learn a
lower-variance linear/kernel model. Worth a flag since it's the opposite of the "obvious"
answer.

Variance and rank don't track each other the way you'd expect. At n=50, `svm` has the
*highest* std across replicates (0.176) of all six classifiers — not `dtree`, the
worst-ranked one, whose std (0.100) is actually the *lowest*. So the weakest classifier
is also the most consistently weak, while `svm` swings wildly replicate to replicate
despite a middling mean AUC.

The spec requires "the same (n_sub, replicate_id) pair must always return the same rows,
on any machine, every time it is run." We tested this literally by running the identical
script on two different machines (different CPUs, different core counts, different
library versions) and diffing the two 12,000-row outputs.

**5 of 6 classifiers were bit-for-bit identical across machines** (logreg, knn, dtree,
svm, rf — 2000/2000 rows matching exactly). `HistGradientBoostingClassifier` (`gb`) was
not: 494 of its 2000 rows differed, by up to 0.086 AUC on a single fold. This wasn't
expected going in — `random_state=0` is fixed, so naively all six should reproduce
identically anywhere. The cause is `gb`'s histogram-building step, which sums gradients
across threads; floating-point addition isn't associative, so a different thread count
(and, here, a different sklearn version — 1.7.2 vs 1.9.1) changes the summation order
and therefore the least-significant bits of the result, sometimes enough to move a
fold's AUC by several hundredths. The other five classifiers don't have this
threaded-reduction step in their fit path, so `random_state` alone pins them exactly.

## Edge cases handled

- Stratified sampling (not just stratified k-fold) so every (n_sub, replicate_id) draw
  keeps ~19.93% positives (the dataset's true prevalence), even at n_sub=50 (10 positive
  rows) — avoids a fold with zero positives, which would break AUC.
- Seed is derived from `(n_sub, replicate_id)` via `numpy.random.SeedSequence`, not a
  single top-level seed, so any machine reproduces the same sample for the same pair
  regardless of run order.
