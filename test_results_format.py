# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas"]
# ///
"""
Validator for results.csv and truth.csv — checks them against the shared
format specs (Week 1 / Week 2 instructions) and the Component B grid. Not part
of the pipeline; run by hand when you want a compliance report.

Run: uv run test_results_format.py [path/to/results.csv] [path/to/truth.csv]
"""
import sys

import pandas as pd

EXPECTED_COLUMNS = ["dataset_id", "protocol_id", "n_sub", "replicate_id", "classifier_id", "fold_id", "auc"]
EXPECTED_N_SUB = [50, 100, 200, 500]
EXPECTED_CLASSIFIERS = {"logreg", "knn", "dtree", "svm", "rf", "gb"}
EXPECTED_N_REPLICATES = 100
EXPECTED_N_FOLDS = 5


def check(path: str) -> None:
    df = pd.read_csv(path)
    failures = []

    if list(df.columns) != EXPECTED_COLUMNS:
        failures.append(f"columns are {list(df.columns)}, expected {EXPECTED_COLUMNS}")

    if df.isna().any().any():
        failures.append("results.csv contains missing values")

    if not df["auc"].between(0, 1).all():
        failures.append("some auc values fall outside [0, 1]")

    if set(df["n_sub"].unique()) != set(EXPECTED_N_SUB):
        failures.append(f"n_sub values are {sorted(df['n_sub'].unique())}, expected {EXPECTED_N_SUB}")

    if set(df["classifier_id"].unique()) != EXPECTED_CLASSIFIERS:
        failures.append(f"classifier_id values are {sorted(df['classifier_id'].unique())}, expected {sorted(EXPECTED_CLASSIFIERS)}")

    if set(df["fold_id"].unique()) != set(range(1, EXPECTED_N_FOLDS + 1)):
        failures.append(f"fold_id values are {sorted(df['fold_id'].unique())}, expected 1..{EXPECTED_N_FOLDS}")

    if (df["dataset_id"] != "synthetic_pilot").any():
        failures.append("dataset_id must be 'synthetic_pilot' throughout")

    if (df["protocol_id"] != "cv5").any():
        failures.append("protocol_id must be 'cv5' throughout")

    # every (n_sub, replicate_id, classifier_id) must have exactly one row per fold, no more, no less
    group_sizes = df.groupby(["n_sub", "replicate_id", "classifier_id"]).size()
    if not (group_sizes == EXPECTED_N_FOLDS).all():
        bad = group_sizes[group_sizes != EXPECTED_N_FOLDS]
        failures.append(f"{len(bad)} (n_sub, replicate_id, classifier_id) groups do not have exactly {EXPECTED_N_FOLDS} fold rows")

    for n_sub in EXPECTED_N_SUB:
        n_rep = df.loc[df["n_sub"] == n_sub, "replicate_id"].nunique()
        if n_rep != EXPECTED_N_REPLICATES:
            failures.append(f"n_sub={n_sub} has {n_rep} distinct replicate_id values, expected {EXPECTED_N_REPLICATES}")

    expected_rows = len(EXPECTED_N_SUB) * EXPECTED_N_REPLICATES * len(EXPECTED_CLASSIFIERS) * EXPECTED_N_FOLDS
    if len(df) != expected_rows:
        failures.append(f"{len(df)} rows total, expected {expected_rows}")

    # determinism: same (n_sub, replicate_id) must always draw the same rows across classifiers —
    # not directly checkable from results.csv alone, but fold_id coverage per classifier is a proxy
    # and is already covered by the group_sizes check above.

    if failures:
        print(f"FAIL — {len(failures)} problem(s):")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)

    print(f"PASS — {path} matches the required results.csv format ({len(df)} rows).")


EXPECTED_TRUTH_COLUMNS = ["dataset_id", "classifier_id", "n_sub", "true_auc"]


def check_truth(path: str) -> None:
    df = pd.read_csv(path, dtype={"n_sub": str})
    failures = []

    if list(df.columns) != EXPECTED_TRUTH_COLUMNS:
        failures.append(f"columns are {list(df.columns)}, expected {EXPECTED_TRUTH_COLUMNS}")
    if df.isna().any().any():
        failures.append("truth.csv contains missing values")
    if not df["true_auc"].between(0, 1).all():
        failures.append("some true_auc values fall outside [0, 1]")
    if (df["dataset_id"] != "synthetic_pilot").any():
        failures.append("dataset_id must be 'synthetic_pilot' throughout")

    expected_n_sub = {str(n) for n in EXPECTED_N_SUB} | {"asymptotic"}
    if set(df["n_sub"].unique()) != expected_n_sub:
        failures.append(f"n_sub values are {sorted(df['n_sub'].unique())}, expected {sorted(expected_n_sub)}")
    if set(df["classifier_id"].unique()) != EXPECTED_CLASSIFIERS:
        failures.append(f"classifier_id values are {sorted(df['classifier_id'].unique())}, expected {sorted(EXPECTED_CLASSIFIERS)}")

    if df.duplicated(["classifier_id", "n_sub"]).any():
        failures.append("duplicate (classifier_id, n_sub) rows")
    expected_rows = len(EXPECTED_CLASSIFIERS) * len(expected_n_sub)
    if len(df) != expected_rows:
        failures.append(f"{len(df)} rows total, expected {expected_rows}")

    if failures:
        print(f"FAIL — {len(failures)} problem(s):")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)

    print(f"PASS — {path} matches the required truth.csv format ({len(df)} rows).")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "results.csv")
    check_truth(sys.argv[2] if len(sys.argv) > 2 else "truth.csv")
