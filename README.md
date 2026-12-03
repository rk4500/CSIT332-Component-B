# CSIT332 · Principles of Machine Learning — Component B (Group 5)

**Are published classifier comparisons reliable?**

CSIT332 · Principles of Machine Learning · Semester Research Project

## Group & Members

**Group 5 — Component B: Experiment Runner & Truth Arm**

| Member | Role | Student ID |
|---|---|---|
| Rudra Krishna | Group Lead | `240780` |
| Tanush Ghule | Member | `240384` |
| Vishwa Sahay | Member | `240316` |

## What This Project Does

Applied machine learning papers routinely compare a handful of classifiers on a few hundred samples and declare a winner. Across four course components, this project measures how often those small-sample comparisons pick the wrong model, how optimistic cross-validation estimates are, and how much data a researcher actually needs to reliably separate two classifiers:

- **Component A (Groups 1 & 7):** Curates large tabular binary classification datasets, standardizes preprocessing on the 70% study pool only, and freezes a stratified 70/30 split per dataset.
- **Component B (Groups 5 & 6 — this repository):** Runs the simulation and truth-arm machinery. For each dataset, it draws deterministic stratified samples from the 70% study pool across six sample sizes (`50, 100, 200, 500, 1000, 2000`), evaluates six fixed classifiers under three paired protocols (`split80`, `cv5`, `repcv5x10`), and establishes each model's *true* AUC on the held-out 30% frozen test set.
- **Component C (Groups 2 & 4):** Computes winner-correct rates, optimism, Kendall's $\tau$, and statistical power (paired $t$-test vs. Nadeau–Bengio corrected $t$-test) from Component B's outputs to build the sample-size calculator.
- **Component D (Groups 3 & 8):** Audits 150 published ML papers under Codebook v2 so real-world claims can be mapped onto the calculator.

## Week 3 Pipeline Design

1. **Six fixed classifiers (per-fold scaling):** Every classifier is wrapped in a `sklearn.pipeline.Pipeline` with `StandardScaler()` fitted strictly inside each training fold:
   - `logreg` — `LogisticRegression(C=1.0, max_iter=1000, random_state=0)`
   - `knn` — `KNeighborsClassifier(n_neighbors=5, n_jobs=1)`
   - `dtree` — `DecisionTreeClassifier(max_depth=5, random_state=0)`
   - `svm` — `SVC(kernel="rbf", C=1.0, gamma="scale", random_state=0)` scored via `decision_function` (no `probability=True` / Platt scaling)
   - `rf` — `RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)`
   - `gb` — `HistGradientBoostingClassifier(max_iter=100, random_state=0)`
2. **Three paired evaluation protocols:** On identical SHA-256-seeded draws derived from `(dataset_id, n_sub, replicate_id)`:
   - `split80`: 1 stratified 80/20 split (replicates `1..100`, `n_sub = 50..2000`)
   - `cv5`: stratified 5-fold CV (replicates `1..100`, `n_sub = 50..2000`)
   - `repcv5x10`: 10× repeated stratified 5-fold CV (replicates `1..50`, `n_sub = 50..500`), where `repeat_id == 1` reuses the `cv5` fits directly
3. **Truth arm & asymptotic stability:**
   - Replicates `1..50` score each `cv5` fold fit on the frozen 30% test set (`truth_<dataset_id>.csv`).
   - Large frozen test sets (`> 10,000` rows) are evaluated on a fixed stratified `10,000`-row subset (`seed=332`).
   - Asymptotic truth & stability fit 10 stratified random subsets of `min(20,000, round(0.9 * pool_size))` rows (`stability_<dataset_id>.csv`).
4. **Low-prevalence guard:** Any `(dataset_id, n_sub)` cell with `round(n_sub * pool_prevalence) < 5` is skipped and logged.
5. **Bit-for-bit determinism:** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `VECLIB_MAXIMUM_THREADS` are pinned to `1` before importing numerical libraries, and `RandomForestClassifier` runs with `n_jobs=1`. Speed is recovered by running independent replicates in parallel processes with `joblib` (`loky`) and sorting output rows canonically.

## Compute Environment

- **Machine:** College server (`nano`, 32-core `Intel Xeon w5-2465X`)
- **OS:** Ubuntu 24.04.3 LTS (`Linux-6.14.0-24-generic-x86_64-with-glibc2.39`)
- **Python:** `3.11.16`
- **Pinned libraries:** See [`requirements.txt`](requirements.txt)

## Repository Structure

```text
Component_B_Project/
├── build_results.py          # Week 3 experiment runner (study arm, truth arm, stability)
├── test_results_format.py    # Schema, repeat-1 reuse, and reference-truth validator
├── requirements.txt          # Exact pinned dependency versions
├── WEEK3_RESULTS.md          # Week 3 findings, Week 2 vs. Week 3 comparison, MD5 audit
├── NOTES.md                  # Week 2 submission notes (preserved)
├── data/                     # Pilot dataset, frozen split, and LMS reference truth
│   ├── synthetic_pilot.csv
│   ├── split_indices.csv
│   └── reference_truth_v2.csv
├── results/<dataset_id>/     # Per-dataset results_*, truth_*, and stability_* CSVs
│   ├── adult/
│   ├── bank_marketing/
│   ├── covertype/
│   ├── credit_default/
│   ├── diabetes130/
│   ├── kick/
│   ├── magic_gamma/
│   └── synthetic_pilot/
├── docs/                     # Weekly assignment specifications (.docx)
└── archive/                  # Archived Week 1 and Week 2 outputs
    ├── week1/
    └── week2/
```

## Usage

Install dependencies in a Python 3.11 environment:

```bash
pip install -r requirements.txt
```

Run an experiment and validate the generated files:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python build_results.py \
  --dataset-id synthetic_pilot \
  --data-csv data/synthetic_pilot.csv \
  --split-file data/split_indices.csv \
  --out-dir results/synthetic_pilot \
  --n-jobs 10

python test_results_format.py \
  --dataset-id synthetic_pilot \
  --reference-truth data/reference_truth_v2.csv
```
