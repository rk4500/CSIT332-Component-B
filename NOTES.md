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

## What surprised us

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
