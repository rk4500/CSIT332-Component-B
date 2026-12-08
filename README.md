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

## Pipeline Design (fixed since Week 3)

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


## Datasets

Thirteen real datasets from Component A plus the synthetic pilot. Every dataset is defined in one row of [`datasets.csv`](datasets.csv): the preparing group, the command that rebuilds it, where the clean CSV and the committed split are, the MD5 from that group's `manifest.csv`, the prevalence, and the sample sizes skipped because they would hold fewer than 5 positives.

| dataset_id | Prepared by | Prevalence | Skipped n_sub |
|---|---|---:|---|
| `magic_gamma` | Group 7 | 0.352 | — |
| `credit_default` | Group 7 | 0.221 | — |
| `online_shoppers` | Group 7 | 0.155 | — |
| `adult` | Group 1 | 0.239 | — |
| `bank_marketing` | Group 1 | 0.117 | — |
| `covertype` | Group 1 | 0.488 | — |
| `diabetes130` | Group 1 | 0.112 | — |
| `kick` | Group 1 | 0.123 | — |
| `porto_seguro` | Group 1 | 0.036 | 50, 100 |
| `aps_failure` | Group 1 | 0.018 | 50, 100, 200 |
| `miniboone` | Group 1 | 0.282 | — |
| `nomao` | Group 1 | 0.286 | — |
| `higgs` | Group 1 | 0.470 | — |
| `synthetic_pilot` | course (in `data/`) | 0.199 | — |

Component A repositories, pinned to the commits whose manifests were checked:

- Group 1: <https://github.com/LIMOUS007/CSIT332_project_group1> @ `290cf2a`
- Group 7: <https://github.com/ibrahgraphix/csit332_project_group1> @ `e08f218`

The clean CSVs are not stored here (some are hundreds of MB); `run_dataset.sh` clones the Component A repository and rebuilds them.

## Reproducing from a Fresh Clone

```bash
git clone https://github.com/rk4500/CSIT332-Component-B.git
cd CSIT332-Component-B
conda create -n compb python=3.11 -y && conda activate compb
pip install -r requirements.txt
```

Then one command per dataset. Each one (1) clones the Component A repo into `external/` and checks out the pinned commit, (2) runs that group's preparation script, (3) checks the clean CSV's MD5 against the group's manifest and the regenerated split against the committed one (`audit/input_audit_<id>.json`), (4) runs `build_results.py` into `results/<id>/`, (5) validates the output with `test_results_format.py`.

```bash
./run_dataset.sh synthetic_pilot
./run_dataset.sh magic_gamma
./run_dataset.sh credit_default
./run_dataset.sh online_shoppers
./run_dataset.sh adult
./run_dataset.sh bank_marketing
./run_dataset.sh covertype
./run_dataset.sh diabetes130
./run_dataset.sh kick
./run_dataset.sh porto_seguro
./run_dataset.sh aps_failure
./run_dataset.sh miniboone
./run_dataset.sh nomao
./run_dataset.sh higgs
```

Settings are environment variables: `PYTHON` (interpreter, default `python`), `N_JOBS` (replicate workers, default 10), `EXTERNAL_DIR` (where Component A repos go, default `./external`), `STAGES` (any of `prep verify run`, default all three), `FORCE_PREP=1` (rebuild the clean CSV even if present). Group 1's scripts download from OpenML; the `openml` package caches the files after the first run.

After all datasets have run, the cross-dataset table (best classifier per sample size):

```bash
python scripts/best_classifier_table.py   # -> analysis/best_classifier_table.md, analysis/best_classifier_by_size.csv
```

**Checked from a fresh clone** (8 December 2026, on `nano`, new clone of this repository with an empty `external/`): `./run_dataset.sh synthetic_pilot` and `./run_dataset.sh online_shoppers` (which cloned Group 7's repository itself) reproduced the committed `results_*`, `truth_*` and `stability_*` files byte for byte (`cmp`), and `STAGES="prep verify" ./run_dataset.sh nomao` cloned Group 1's repository, rebuilt the CSV and matched the manifest MD5 under the CRLF rule. The OpenML download cache on the server was already warm.

`scripts/run_week4_batch.sh` is the batch driver used on the server for Week 4 (prep of six datasets in parallel, then the pipeline three at a time).

### Note on Group 1's MD5s

Group 1 produced `manifest.csv` on Windows, where the CSVs are written with CRLF line endings; on Linux the same scripts write LF. The regenerated file therefore has a different raw MD5, but converting every LF to CRLF reproduces the manifest MD5 exactly. `scripts/verify_input.py` applies this rule only to Group 1 datasets (`md5_rule = crlf` in `datasets.csv`) and only when the file has no CR of its own. All ten Group 1 datasets and all three Group 7 datasets match (see `audit/`).

## Run Times

All runs on the college server `nano`: 32-core Intel Xeon w5-2465X, Ubuntu 24.04.3 LTS, Python 3.11.16, packages exactly as in `requirements.txt`. "Run" is `elapsed_seconds` from `results/<id>/run_meta_<id>.json` (pipeline only, all sample sizes, three protocols, truth arm, 10 asymptotic fits). Runs shared the machine: in Week 3, credit_default, bank_marketing, adult, covertype, diabetes130 and kick ran in pairs with `n_jobs=9` each (how the pilot and magic_gamma were scheduled was not recorded); Week 4 ran three at once with `n_jobs=10` each, so a dataset run alone would be somewhat faster. "Prep" is Component A's preparation script on the same machine (OpenML download included where the `openml` cache was cold).

| dataset_id | Rows | Features | n_jobs | Concurrent runs | Prep (s) | Run (s) | Week |
|---|---:|---:|---:|---:|---:|---:|---|
| `synthetic_pilot` | 20,000 | 10 | 18 | — | — | 171 | 3 |
| `magic_gamma` | 19,020 | 10 | 9 | — | — | 257 | 3 |
| `credit_default` | 30,000 | 30 | 9 | 2 | — | 394 | 3 |
| `bank_marketing` | 45,211 | 39 | 9 | 2 | — | 385 | 3 |
| `adult` | 48,842 | 96 | 9 | 2 | — | 470 | 3 |
| `covertype` | 581,012 | 54 | 9 | 2 | — | 459 | 3 |
| `diabetes130` | 101,766 | 133 | 9 | 2 | — | 753 | 3 |
| `kick` | 72,983 | 180 | 9 | 2 | — | 797 | 3 |
| `online_shoppers` | 12,330 | 67 | 10 | 3 | 2 | 372 | 4 |
| `nomao` | 34,465 | 145 | 10 | 3 | 12 | 503 | 4 |
| `aps_failure` | 76,000 | 159 | 10 | 3 | 31 | 398 | 4 |
| `miniboone` | 129,596 | 50 | 10 | 3 | 41 | 499 | 4 |
| `higgs` | 1,000,000 | 28 | 10 | 3 | 76 | 494 | 4 |
| `porto_seguro` | 595,212 | 119 | 10 | 3 | 108 | 465 | 4 |

Week 3 prep times were not recorded. The per-dataset run times sum to about 1.8 hours; the six Week 4 datasets finished in 18 minutes end to end (12:23:58 to 12:42:03 IST, 8 December 2026).

## Repository Structure

```text
Component_B_Project/
├── build_results.py          # experiment runner (study arm, truth arm, stability) — unchanged since Week 3
├── test_results_format.py    # schema, repeat-1 reuse, and reference-truth validator
├── run_dataset.sh            # one command per dataset: prep -> verify -> run -> validate
├── datasets.csv              # registry of all 14 datasets (source, prep command, split, manifest MD5, skips)
├── requirements.txt          # exact pinned dependency versions
├── scripts/
│   ├── verify_input.py           # MD5 vs manifest + regenerated vs committed split
│   ├── best_classifier_table.py  # Week 4 Task 2 cross-dataset table
│   └── run_week4_batch.sh        # server batch used for Week 4
├── results/<dataset_id>/     # results_*, truth_*, stability_* CSVs + run_meta_*.json (machine, versions, time)
├── audit/                    # input_audit_<id>.json: MD5 and split check per dataset
├── analysis/                 # best_classifier_table.md / best_classifier_by_size.csv
├── WEEK3_RESULTS.md          # Week 3 findings
├── WEEK4_RESULTS.md          # Week 4 findings: MD5 audit, best classifier by size, crossover count
├── NOTES.md                  # Week 2 submission notes (preserved)
├── data/                     # synthetic pilot, its split, LMS reference truth
├── docs/                     # weekly assignment specifications (.docx)
└── archive/                  # Week 1 and Week 2 outputs
```
