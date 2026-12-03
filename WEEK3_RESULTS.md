# Component B — Week 3 Results & Analysis (Group 5)

## 1. Compute Environment & Determinism Verification

All Week 3 experiments were executed on the college compute server (`nano`: 32-core `Intel Xeon w5-2465X`, Ubuntu 24.04.3 LTS / `Linux-6.14.0-24-generic-x86_64-with-glibc2.39`) using Python `3.11.16` and the pinned environment in [`requirements.txt`](requirements.txt) (`numpy==2.4.6`, `pandas==3.0.6`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `joblib==1.6.0`, `threadpoolctl==3.8.0`, `openml==0.15.1`).

To eliminate thread-level floating-point summation drift across runs and machines, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `VECLIB_MAXIMUM_THREADS` are pinned to `1` before importing numerical libraries, and both `RandomForestClassifier` and `KNeighborsClassifier` run with `n_jobs=1`. Parallelism is applied strictly across independent replicates via `joblib.Parallel(..., backend="loky")`, with rows sorted canonically before writing CSVs.

### Single-Threaded Determinism Check

Running `build_results.py --dataset-id synthetic_pilot --n-sub 50 --skip-asymptotic` independently with `--n-jobs 1` and `--n-jobs 4` (`18,600` rows across `split80`, `cv5`, and `repcv5x10` for all six classifiers, including `rf` and `gb`) produced byte-identical outputs:

- `--n-jobs 1` SHA-256: `40ee27a147d0123f94e1fb74c6c6002b498c14b80e4d68f5d5b7d160a67db299`
- `--n-jobs 4` SHA-256: `40ee27a147d0123f94e1fb74c6c6002b498c14b80e4d68f5d5b7d160a67db299`
- `cmp` result: **0 byte differences**.

---

## 2. Comparison with Week 2 Results & Explanation of Changes

Comparing Week 2 ([`archive/week2/truth.csv`](archive/week2/truth.csv)) against Week 3 ([`results/synthetic_pilot/truth_synthetic_pilot.csv`](results/synthetic_pilot/truth_synthetic_pilot.csv)) on `data/synthetic_pilot.csv` shows the exact impact of the Week 3 specification updates:

### Truth-Arm AUC: Week 2 vs. Week 3 (`synthetic_pilot`)

| n_sub | Classifier | Week 2 AUC | Week 3 AUC | Δ (W3 − W2) |
|---:|---|---:|---:|---:|
| 50 | `logreg` | 0.6876 | 0.6879 | +0.0003 |
| 50 | `svm` | 0.6122 | 0.6808 | **+0.0687** |
| 50 | `rf` | 0.6572 | 0.6596 | +0.0024 |
| 50 | `gb` | 0.6305 | 0.6318 | +0.0013 |
| 50 | `knn` | 0.6306 | 0.6323 | +0.0017 |
| 50 | `dtree` | 0.5603 | 0.5629 | +0.0027 |
| 100 | `logreg` | 0.7271 | 0.7165 | -0.0107 |
| 100 | `svm` | 0.7231 | 0.7079 | -0.0152 |
| 100 | `rf` | 0.6927 | 0.6832 | -0.0095 |
| 100 | `gb` | 0.6797 | 0.6735 | -0.0062 |
| 100 | `knn` | 0.6618 | 0.6454 | -0.0164 |
| 100 | `dtree` | 0.5718 | 0.5749 | +0.0031 |
| 200 | `logreg` | 0.7573 | 0.7561 | -0.0012 |
| 200 | `svm` | 0.7560 | 0.7508 | -0.0052 |
| 200 | `rf` | 0.7239 | 0.7180 | -0.0059 |
| 200 | `gb` | 0.7236 | 0.7185 | -0.0051 |
| 200 | `knn` | 0.6775 | 0.6722 | -0.0053 |
| 200 | `dtree` | 0.5945 | 0.5892 | -0.0053 |
| 500 | `logreg` | 0.7740 | 0.7736 | -0.0004 |
| 500 | `svm` | 0.7861 | 0.7876 | +0.0015 |
| 500 | `rf` | 0.7501 | 0.7523 | +0.0022 |
| 500 | `gb` | 0.7623 | 0.7617 | -0.0006 |
| 500 | `knn` | 0.6940 | 0.6974 | +0.0034 |
| 500 | `dtree` | 0.6269 | 0.6314 | +0.0045 |
| asymptotic | `logreg` | 0.7875 | 0.7876 | +0.0001 |
| asymptotic | `svm` | 0.8230 | 0.8234 | +0.0004 |
| asymptotic | `rf` | 0.8132 | 0.8129 | -0.0003 |
| asymptotic | `gb` | 0.8389 | 0.8388 | -0.0001 |
| asymptotic | `knn` | 0.7439 | 0.7426 | -0.0013 |
| asymptotic | `dtree` | 0.7344 | 0.7335 | -0.0009 |

### Asymptotic Stability: Week 2 vs. Week 3 (`synthetic_pilot`)

| Classifier | Week 2 Mean / Std / Range | Week 3 Mean / Std / Range |
|---|---|---|
| `logreg` | 0.7875 / 0.0004 / 0.0011 | 0.7876 / 0.0002 / 0.0009 |
| `knn` | 0.7439 / 0.0018 / 0.0057 | 0.7426 / 0.0037 / 0.0112 |
| `dtree` | 0.7344 / 0.0039 / 0.0103 | 0.7335 / 0.0031 / 0.0104 |
| `svm` | 0.8230 / 0.0010 / 0.0031 | 0.8234 / 0.0013 / 0.0047 |
| `rf` | 0.8132 / 0.0019 / 0.0058 | 0.8129 / 0.0014 / 0.0046 |
| `gb` | 0.8389 / 0.0027 / 0.0101 | 0.8388 / 0.0019 / 0.0059 |

### Why the Numbers Changed

1. **SVM jumps `+0.0687` at `n_sub=50` (`0.6122 → 0.6808`):** In Week 2, `SVC(..., probability=True)` fit internal 5-fold Platt scaling on 40-row training folds; unstable calibration flipped predicted probability rankings in a large share of fits, artificially pushing `svm` down to 5th place at `n=50`. Scoring via `decision_function` restores `svm` to 2nd place (`0.6808`), just `0.0071` behind `logreg` (`0.6879`).
2. **Per-fold `StandardScaler` & dataset-scoped SHA-256 seeds:** Wrapping every classifier in `Pipeline([("scaler", StandardScaler()), ("clf", ...)])` fits scaling inside each fold rather than relying on dataset-level standardization, and seeds now hash `(dataset_id, n_sub, replicate_id)`. Together these introduce small replicate-draw shifts at intermediate sizes (notably `n=100`, `-0.006` to `-0.016`), while asymptotic truth on the full pool remains virtually identical (`|Δ| <= 0.0013` across all six classifiers).
3. **Single-threaded determinism (`n_jobs=1` + thread caps):** Week 2 relied on implicit BLAS/OpenMP threading (`scikit-learn 1.7.2`), which caused non-associative floating-point summation differences in `gb` across machines. Pinning threads to `1` and running `scikit-learn 1.9.1` makes every classifier deterministic across worker counts and reduces asymptotic `rf` range (`0.0058 → 0.0046`) and `gb` range (`0.0101 → 0.0059`).
4. **Expanded grid & protocols:** Week 3 adds `n_sub ∈ {1000, 2000}`, adds `split80` and `repcv5x10` (with the new `repeat_id` column and repeat-1 reuse of `cv5`, expanding from `12,000` to `81,600` rows per dataset), and runs on seven real Component A datasets in addition to `synthetic_pilot`.

---

## 3. Task 2 — Synthetic Pilot Validation ([`truth_synthetic_pilot.csv`](results/synthetic_pilot/truth_synthetic_pilot.csv) vs. [`reference_truth_v2.csv`](data/reference_truth_v2.csv))

| n_sub | Classifier | Ours | Reference | Diff (Ours − Ref) | \|Diff\| |
|---:|---|---:|---:|---:|---:|
| 50 | `dtree` | 0.562939 | 0.559023 | +0.003916 | 0.003916 |
| 50 | `gb` | 0.631769 | 0.624405 | +0.007364 | 0.007364 |
| 50 | `knn` | 0.632308 | 0.626993 | +0.005315 | 0.005315 |
| 50 | `logreg` | 0.687914 | 0.683231 | +0.004683 | 0.004683 |
| 50 | `rf` | 0.659577 | 0.655469 | +0.004108 | 0.004108 |
| 50 | `svm` | 0.680835 | 0.677422 | +0.003413 | 0.003413 |
| 100 | `dtree` | 0.574890 | 0.579589 | -0.004699 | 0.004699 |
| 100 | `gb` | 0.673536 | 0.686255 | -0.012719 | 0.012719 |
| 100 | `knn` | 0.645388 | 0.667109 | -0.021721 | 0.021721 |
| 100 | `logreg` | 0.716460 | 0.729910 | -0.013450 | 0.013450 |
| 100 | `rf` | 0.683175 | 0.698039 | -0.014864 | 0.014864 |
| 100 | `svm` | 0.707864 | 0.726183 | -0.018319 | 0.018319 |
| 200 | `dtree` | 0.589231 | 0.591804 | -0.002573 | 0.002573 |
| 200 | `gb` | 0.718501 | 0.718551 | -0.000050 | 0.000050 |
| 200 | `knn` | 0.672207 | 0.678039 | -0.005832 | 0.005832 |
| 200 | `logreg` | 0.756083 | 0.754783 | +0.001300 | 0.001300 |
| 200 | `rf` | 0.717969 | 0.724749 | -0.006780 | 0.006780 |
| 200 | `svm` | 0.750810 | 0.755097 | -0.004287 | 0.004287 |
| 500 | `dtree` | 0.631376 | 0.631652 | -0.000276 | 0.000276 |
| 500 | `gb` | 0.761737 | 0.758359 | +0.003378 | 0.003378 |
| 500 | `knn` | 0.697405 | 0.697663 | -0.000258 | 0.000258 |
| 500 | `logreg` | 0.773613 | 0.773402 | +0.000211 | 0.000211 |
| 500 | `rf` | 0.752346 | 0.754869 | -0.002523 | 0.002523 |
| 500 | `svm` | 0.787600 | 0.785877 | +0.001723 | 0.001723 |
| 1000 | `dtree` | 0.660663 | 0.668838 | -0.008175 | 0.008175 |
| 1000 | `gb` | 0.785894 | 0.782971 | +0.002923 | 0.002923 |
| 1000 | `knn` | 0.713861 | 0.711448 | +0.002413 | 0.002413 |
| 1000 | `logreg` | 0.780974 | 0.780675 | +0.000299 | 0.000299 |
| 1000 | `rf` | 0.770103 | 0.773361 | -0.003258 | 0.003258 |
| 1000 | `svm` | 0.806773 | 0.804412 | +0.002361 | 0.002361 |
| 2000 | `dtree` | 0.693007 | 0.697333 | -0.004326 | 0.004326 |
| 2000 | `gb` | 0.803820 | 0.801337 | +0.002483 | 0.002483 |
| 2000 | `knn` | 0.724965 | 0.723502 | +0.001463 | 0.001463 |
| 2000 | `logreg` | 0.784561 | 0.785293 | -0.000732 | 0.000732 |
| 2000 | `rf` | 0.784462 | 0.788183 | -0.003721 | 0.003721 |
| 2000 | `svm` | 0.817454 | 0.815345 | +0.002109 | 0.002109 |
| asymptotic | `dtree` | 0.733488 | 0.739489 | -0.006001 | 0.006001 |
| asymptotic | `gb` | 0.838786 | 0.837906 | +0.000880 | 0.000880 |
| asymptotic | `knn` | 0.742618 | 0.738091 | +0.004527 | 0.004527 |
| asymptotic | `logreg` | 0.787607 | 0.788644 | -0.001037 | 0.001037 |
| asymptotic | `rf` | 0.812861 | 0.814713 | -0.001852 | 0.001852 |
| asymptotic | `svm` | 0.823416 | 0.816571 | +0.006845 | 0.006845 |

- **Largest absolute difference:** `0.021721` at `(n_sub=100, knn)` (`0.645388` vs. `0.667109`).
- **Diagnostic on `n_sub=100`:** All 36 cells at `n_sub ∈ {50, 200, 500, 1000, 2000}` and `asymptotic` agree within `<= 0.008175`, and the classifier ranking at every sample size — including `n_sub=100` (`logreg > svm > rf > gb > knn > dtree`) — matches `data/reference_truth_v2.csv`. The `n=100` offset reflects three finite-sample variance effects stacking in the same direction: (1) our `seed=332` frozen test set (`data/split_indices.csv`) is slightly harder than the 14,000-row pool (5-fold CV `logreg` AUC `0.7880` on test vs. `0.8007` on pool), (2) replicates `1..50` drew slightly harder 100-row samples (`rep 51..100` gave `logreg = 0.7307 ± 0.0026` vs. `0.7165 ± 0.0044`, and 200 replicates gave `knn = 0.6503 ± 0.0018`), and (3) the reference run itself had a high `knn` draw at `n=100` (`0.627 → 0.667 → 0.678`).

---

## 4. Regenerated Real Datasets, Splits, Caps & Skipped Cells

All seven real datasets were regenerated from Component A's preparation scripts (`LIMOUS007/CSIT332_project_group1` and `ibrahgraphix/csit332_project_group1`) and evaluated using Component A's committed frozen 70/30 splits:

| dataset_id | Prep Group | Rows | Features | Pool / Test (Eval) | Pool Prev | Committed Split File | Regenerated MD5 | Manifest Verification |
|---|---|---:|---:|---|---:|---|---|---|
| `magic_gamma` | Group 7 | 19,020 | 10 | 13,314 / 5,706 (5,706) | 0.3517 | `splits/magic_gamma_split.csv` | `29cc560f9ee144872fbede691ee3e50c` | Exact MD5 & split match |
| `credit_default` | Group 7 | 30,000 | 30 | 21,000 / 9,000 (9,000) | 0.2212 | `splits/credit_default_split.csv` | `2bc02c1bb1ebff8f741e933237ec436a` | Exact MD5 & split match |
| `bank_marketing` | Group 1 | 45,211 | 39 | 31,647 / 13,564 (10,000) | 0.1170 | `data/bank_marketing_split.json` | `5ab568a561c5e2779276de39052d27f1` | Exact CRLF MD5 (`fabc72804f2106f14a7248124b9e0581`) & split match |
| `adult` | Group 1 | 48,842 | 96 | 34,189 / 14,653 (10,000) | 0.2393 | `data/adult_split.json` | `3c71bea73676ab941bdbd2c0193bc291` | Exact CRLF MD5 (`f4d5087d824677a47d3d509406535c18`) & split match |
| `covertype` | Group 1 | 581,012 | 54 | 406,708 / 174,304 (10,000) | 0.4876 | `data/covertype_split.json` | `55a900eaf85c13f0c9ff908428aaa222` | Exact CRLF MD5 (`228ed09df4a8f096db445be7f36ce118`) & split match |
| `diabetes130` | Group 1 | 101,766 | 133 | 71,236 / 30,530 (10,000) | 0.1116 | `data/diabetes130_split.json` | `e0f71e4adcaa10f0af65d1413e2e06f9` | Exact CRLF MD5 (`ae483b2dbbd34bd9642993f850b8ad5d`) & split match |
| `kick` | Group 1 | 72,983 | 180 | 51,088 / 21,895 (10,000) | 0.1230 | `data/kick_split.json` | `218409f6fedd1f549b96300fa5ad4640` | Exact CRLF MD5 (`f0ee2dd5c64ad6b87bdebb3f55fc7c57`) & split match |

- **Line-ending MD5 note:** Group 1 generated `manifest.csv` on Windows (`\r\n` line endings), whereas Linux `to_csv` writes `\n`. Converting `\n → \r\n` reproduces Group 1's manifest MD5s byte-for-byte on all five datasets, and all regenerated `pool_idx` / `test_idx` arrays match Group 1's committed JSONs 100%.
- **Test-set & asymptotic caps:** Frozen test sets exceeding `10,000` rows (`bank_marketing`, `adult`, `covertype`, `diabetes130`, `kick`) are scored on a fixed stratified `10,000`-row subset (`test_cap_seed = 332`). Asymptotic fits use `n_asym = min(20,000, round(0.9 * pool_size))` (`12,600` for `synthetic_pilot`, `11,983` for `magic_gamma`, `18,900` for `credit_default`, and `20,000` for the remaining five datasets).
- **Skipped cells:** **None.** Every dataset has `pool_prevalence >= 0.1116`, yielding `>= 6` positives even at `n_sub=50`. All eight datasets produced `81,600` rows in `results_<dataset_id>.csv`, `42` rows in `truth_<dataset_id>.csv`, and `6` rows in `stability_<dataset_id>.csv`, and all passed `test_results_format.py`.

---

## 5. Best Classifier at Each Sample Size (Truth Arm)

| dataset_id | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 | asymptotic |
|---|---|---|---|---|---|---|---|
| `synthetic_pilot` | `logreg` (0.6879) | `logreg` (0.7165) | `logreg` (0.7561) | `svm` (0.7876) | `svm` (0.8068) | `svm` (0.8175) | `gb` (0.8388) |
| `magic_gamma` | `svm` (0.7971) | `rf` (0.8376) | `rf` (0.8657) | `rf` (0.8900) | `rf` (0.9033) | `rf` (0.9127) | `gb` (0.9334) |
| `credit_default` | `rf` (0.6575) | `rf` (0.6897) | `rf` (0.7039) | `rf` (0.7254) | `rf` (0.7337) | `rf` (0.7404) | `gb` (0.7727) |
| `bank_marketing` | `svm` (0.6378) | `svm` (0.6613) | `rf` (0.6858) | `rf` (0.7128) | `rf` (0.7282) | `rf` (0.7436) | `gb` (0.7901) |
| `adult` | `rf` (0.8013) | `rf` (0.8252) | `rf` (0.8477) | `rf` (0.8673) | `rf` (0.8772) | `gb` (0.8866) | `gb` (0.9230) |
| `covertype` | `rf` (0.6718) | `rf` (0.7245) | `rf` (0.7651) | `rf` (0.8116) | `rf` (0.8383) | `rf` (0.8616) | `rf` (0.9417) |
| `diabetes130` | `svm` (0.5368) | `rf` (0.5497) | `rf` (0.5586) | `rf` (0.5801) | `rf` (0.5912) | `rf` (0.6052) | `gb` (0.6713) |
| `kick` | `rf` (0.5994) | `rf` (0.6163) | `rf` (0.6473) | `rf` (0.6776) | `rf` (0.6928) | `rf` (0.7012) | `gb` (0.7482) |

### Key Patterns & Near-Ties
- **Real data differs sharply from `synthetic_pilot`:** Whereas `logreg` and `svm` lead `synthetic_pilot` up to `n=2000`, **`rf` leads small and medium samples (`n = 100..2000`) on almost every real dataset**, while **`gb` overtakes asymptotically** in 6 of the 7 real datasets (`covertype` keeps `rf` on top even at `n_asym=20,000`: `0.9417` vs. `gb` `0.9151`).
- **Very tight crossovers (gap `< 0.003`):**
  - `adult` at `n=2000`: `gb` `0.8866` vs. `rf` `0.8864` (gap `0.0002`), and `n=1000`: `rf` `0.8772` vs. `logreg` `0.8742` (gap `0.0030`)
  - `diabetes130` asymptotic: `gb` `0.6713` vs. `logreg` `0.6711` (gap `0.0002`), and `n=100`: `rf` `0.5497` vs. `svm` `0.5487` (gap `0.0010`)
  - `magic_gamma` asymptotic: `gb` `0.9334` vs. `rf` `0.9329` (gap `0.0005`)
  - `kick` at `n=100`: `rf` `0.6163` vs. `svm` `0.6147` (gap `0.0016`)

---

## 6. Asymptotic Stability Across Datasets (`std / range` over 10 fits)

| dataset_id | `logreg` | `knn` | `dtree` | `svm` | `rf` | `gb` |
|---|---|---|---|---|---|---|
| `synthetic_pilot` | 0.0002 / 0.0009 | 0.0037 / 0.0112 | 0.0031 / 0.0104 | 0.0013 / 0.0047 | 0.0014 / 0.0046 | 0.0019 / 0.0059 |
| `magic_gamma` | 0.0002 / 0.0005 | 0.0016 / 0.0043 | 0.0016 / 0.0051 | 0.0005 / 0.0013 | 0.0003 / 0.0009 | 0.0010 / 0.0026 |
| `credit_default` | 0.0004 / 0.0011 | 0.0030 / 0.0094 | 0.0052 / 0.0153 | 0.0015 / 0.0056 | 0.0027 / 0.0081 | 0.0011 / 0.0037 |
| `bank_marketing` | 0.0010 / 0.0033 | 0.0039 / 0.0113 | 0.0221 / 0.0725 | 0.0045 / 0.0132 | 0.0036 / 0.0099 | 0.0026 / 0.0090 |
| `adult` | 0.0003 / 0.0010 | 0.0029 / 0.0093 | 0.0029 / 0.0103 | 0.0009 / 0.0026 | 0.0013 / 0.0045 | 0.0008 / 0.0027 |
| `covertype` | 0.0003 / 0.0009 | 0.0022 / 0.0075 | 0.0038 / 0.0123 | 0.0009 / 0.0032 | 0.0016 / 0.0050 | 0.0019 / 0.0059 |
| `diabetes130` | 0.0046 / 0.0119 | 0.0055 / 0.0192 | 0.0067 / 0.0240 | 0.0068 / 0.0225 | 0.0063 / 0.0204 | 0.0049 / 0.0145 |
| `kick` | 0.0026 / 0.0088 | 0.0074 / 0.0233 | 0.0034 / 0.0118 | 0.0076 / 0.0277 | 0.0032 / 0.0093 | 0.0046 / 0.0155 |
