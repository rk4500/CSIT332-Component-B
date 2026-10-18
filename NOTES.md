# Component B — submission note (Week 2: truth arm)

## Runtime

Ran the full experiment (4 sample sizes x 100 replicates x 6 classifiers x 5 folds = 12,000 rows,
plus the truth arm and the abundant-data fits) on the college server only:

| Machine | Wall time | CPU time | sklearn / python |
|---|---|---|---|
| College server (32-core, `ml@` account, capped at 10 threads) | 7m 20s | 32m 39s (~4.5 cores avg) | 1.7.2 / `/opt/anaconda3` |

No explicit parallelism; the speedup is numpy/scikit-learn's own threading. The study arm and
truth arm share one set of fits: each fold fit is scored on its held-out fold (`results.csv`) and,
for replicates 1-50, on the frozen test set (`truth.csv`). `results.csv` is re-run from the pool
only; the Week 1 version is kept as `week1_archive/results_week1.csv`.

## What surprised us

The best classifier changes with sample size, and it is not the one that is best with abundant data:

| n_sub | logreg | knn | dtree | svm | rf | gb | best |
|---|---|---|---|---|---|---|---|
| 50 | 0.688 | 0.631 | 0.560 | 0.612 | 0.657 | 0.630 | logreg |
| 100 | 0.727 | 0.662 | 0.572 | 0.723 | 0.693 | 0.680 | logreg |
| 200 | 0.757 | 0.677 | 0.595 | 0.756 | 0.724 | 0.724 | logreg (svm within 0.001) |
| 500 | 0.774 | 0.694 | 0.627 | 0.786 | 0.750 | 0.762 | svm |
| asymptotic | 0.787 | 0.744 | 0.734 | 0.823 | 0.813 | 0.839 | gb |

`gb` is the strongest model on this data once there is enough of it, but at n=50 it ranks only 4th
of 6 (0.630), behind logreg, rf and knn. At n=200 logreg and svm are separated by 0.001, so the
winner there is effectively a tie.

Stability of the abundant-data row (10 fits on random 90% subsets of the pool, tested on the frozen
set; std uses ddof=1). Reported as they came out, nothing adjusted:

| classifier | std | range |
|---|---|---|
| logreg | 0.0004 | 0.0011 |
| knn | 0.0018 | 0.0057 |
| dtree | 0.0039 | 0.0103 |
| svm | 0.0010 | 0.0031 |
| rf | 0.0019 | 0.0058 |
| gb | 0.0027 | 0.0101 |

Against the 0.005 threshold, all six pass on standard deviation; knn, dtree, rf and gb fail on range.

## Edge cases handled

- Stratified 70/30 split (`random_state=332`) into a 14,000-row pool and a 6,000-row frozen test
  set, prevalence 0.1993 in both. Row assignment is saved in `split_indices.csv`, so the partition
  can be reproduced exactly.
- Samples are drawn only from the pool, with the same `(n_sub, replicate_id)` seeds as Week 1, and
  stratified so every draw keeps ~19.93% positives even at n_sub=50.
- Truth uses replicates 1-50 only (`results.csv` keeps all 100), training on exactly the same
  four-fifths of each sample as the study arm.
