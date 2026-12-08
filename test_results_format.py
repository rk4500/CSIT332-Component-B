# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy"]
# ///
"""
Validator for Component B Week 3 outputs:
  results_<dataset_id>.csv
  truth_<dataset_id>.csv
  stability_<dataset_id>.csv
and optional comparison against reference_truth_v2.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_RESULTS_COLUMNS = [
    "dataset_id",
    "protocol_id",
    "n_sub",
    "replicate_id",
    "classifier_id",
    "repeat_id",
    "fold_id",
    "auc",
]
EXPECTED_TRUTH_COLUMNS = ["dataset_id", "classifier_id", "n_sub", "true_auc"]
EXPECTED_STABILITY_COLUMNS = ["classifier_id", "mean", "std", "range", "n_fits"]
ALL_N_SUB = [50, 100, 200, 500, 1000, 2000]
EXPECTED_CLASSIFIERS = {"logreg", "knn", "dtree", "svm", "rf", "gb"}
# roc_auc_score can land one float ULP outside [0, 1] on a perfectly separated
# fold (e.g. 1.0000000000000002), so the range check allows rounding error.
AUC_TOL = 1e-9


def check_results(path: Path, dataset_id: str, surviving_n_sub: list[int]) -> list[str]:
    df = pd.read_csv(path)
    failures: list[str] = []

    if list(df.columns) != EXPECTED_RESULTS_COLUMNS:
        failures.append(f"results columns are {list(df.columns)}, expected {EXPECTED_RESULTS_COLUMNS}")
        return failures

    if df.isna().any().any():
        failures.append("results contains missing values")

    if not df["auc"].between(-AUC_TOL, 1 + AUC_TOL).all():
        failures.append("some auc values fall outside [0, 1]")

    if (df["dataset_id"] != dataset_id).any():
        failures.append(f"dataset_id must be '{dataset_id}' throughout")

    if set(df["classifier_id"].unique()) != EXPECTED_CLASSIFIERS:
        failures.append(f"classifier_id set is {sorted(df['classifier_id'].unique())}")

    expected_rows = 0
    for n_sub in surviving_n_sub:
        # split80: 100 reps * 6 clfs * 1 repeat * 1 fold = 600
        sub_s80 = df[(df["protocol_id"] == "split80") & (df["n_sub"] == n_sub)]
        if len(sub_s80) != 600:
            failures.append(f"split80 n_sub={n_sub}: {len(sub_s80)} rows, expected 600")
        elif (
            set(sub_s80["replicate_id"].unique()) != set(range(1, 101))
            or set(sub_s80["repeat_id"].unique()) != {1}
            or set(sub_s80["fold_id"].unique()) != {1}
        ):
            failures.append(f"split80 n_sub={n_sub}: bad replicate/repeat/fold coverage")
        expected_rows += 600

        # cv5: 100 reps * 6 clfs * 1 repeat * 5 folds = 3000
        sub_cv5 = df[(df["protocol_id"] == "cv5") & (df["n_sub"] == n_sub)]
        if len(sub_cv5) != 3000:
            failures.append(f"cv5 n_sub={n_sub}: {len(sub_cv5)} rows, expected 3000")
        elif (
            set(sub_cv5["replicate_id"].unique()) != set(range(1, 101))
            or set(sub_cv5["repeat_id"].unique()) != {1}
            or set(sub_cv5["fold_id"].unique()) != {1, 2, 3, 4, 5}
        ):
            failures.append(f"cv5 n_sub={n_sub}: bad replicate/repeat/fold coverage")
        expected_rows += 3000

        # repcv5x10: n_sub <= 500 -> 50 reps * 6 clfs * 10 repeats * 5 folds = 15000
        sub_rep = df[(df["protocol_id"] == "repcv5x10") & (df["n_sub"] == n_sub)]
        if n_sub <= 500:
            if len(sub_rep) != 15000:
                failures.append(f"repcv5x10 n_sub={n_sub}: {len(sub_rep)} rows, expected 15000")
            elif (
                set(sub_rep["replicate_id"].unique()) != set(range(1, 51))
                or set(sub_rep["repeat_id"].unique()) != set(range(1, 11))
                or set(sub_rep["fold_id"].unique()) != {1, 2, 3, 4, 5}
            ):
                failures.append(f"repcv5x10 n_sub={n_sub}: bad replicate/repeat/fold coverage")
            expected_rows += 15000

            # Verify repeat_id == 1 reuses cv5 exactly
            left = sub_cv5[sub_cv5["replicate_id"] <= 50].sort_values(
                ["replicate_id", "classifier_id", "fold_id"]
            )
            right = sub_rep[sub_rep["repeat_id"] == 1].sort_values(
                ["replicate_id", "classifier_id", "fold_id"]
            )
            if len(left) != len(right) or not np.allclose(
                left["auc"].to_numpy(), right["auc"].to_numpy(), atol=1e-12, rtol=0.0
            ):
                failures.append(f"repcv5x10 n_sub={n_sub}: repeat_id==1 does not match cv5")
        else:
            if len(sub_rep) != 0:
                failures.append(f"repcv5x10 n_sub={n_sub}: expected 0 rows, got {len(sub_rep)}")

    if len(df) != expected_rows:
        failures.append(f"total results rows = {len(df)}, expected {expected_rows}")

    if df.duplicated(["protocol_id", "n_sub", "replicate_id", "classifier_id", "repeat_id", "fold_id"]).any():
        failures.append("duplicate key rows in results")

    return failures


def check_truth(path: Path, dataset_id: str, surviving_n_sub: list[int]) -> tuple[list[str], pd.DataFrame]:
    df = pd.read_csv(path, dtype={"n_sub": str})
    failures: list[str] = []

    if list(df.columns) != EXPECTED_TRUTH_COLUMNS:
        failures.append(f"truth columns are {list(df.columns)}, expected {EXPECTED_TRUTH_COLUMNS}")
        return failures, df

    if df.isna().any().any():
        failures.append("truth contains missing values")
    if not df["true_auc"].between(-AUC_TOL, 1 + AUC_TOL).all():
        failures.append("some true_auc values fall outside [0, 1]")
    if (df["dataset_id"] != dataset_id).any():
        failures.append(f"truth dataset_id must be '{dataset_id}' throughout")

    expected_n_sub = {str(n) for n in surviving_n_sub} | {"asymptotic"}
    if set(df["n_sub"].unique()) != expected_n_sub:
        failures.append(f"truth n_sub set is {sorted(df['n_sub'].unique())}, expected {sorted(expected_n_sub)}")
    if set(df["classifier_id"].unique()) != EXPECTED_CLASSIFIERS:
        failures.append(f"truth classifier_id set is {sorted(df['classifier_id'].unique())}")
    if df.duplicated(["classifier_id", "n_sub"]).any():
        failures.append("duplicate (classifier_id, n_sub) rows in truth")
    if len(df) != len(EXPECTED_CLASSIFIERS) * len(expected_n_sub):
        failures.append(f"truth rows = {len(df)}, expected {len(EXPECTED_CLASSIFIERS) * len(expected_n_sub)}")

    return failures, df


def check_stability(path: Path) -> list[str]:
    df = pd.read_csv(path)
    failures: list[str] = []
    if list(df.columns) != EXPECTED_STABILITY_COLUMNS:
        failures.append(f"stability columns are {list(df.columns)}, expected {EXPECTED_STABILITY_COLUMNS}")
        return failures
    if df.isna().any().any():
        failures.append("stability contains missing values")
    if set(df["classifier_id"].unique()) != EXPECTED_CLASSIFIERS or len(df) != 6:
        failures.append("stability must have 1 row per classifier (6 rows)")
    if not (df["n_fits"] == 10).all():
        failures.append("stability n_fits must be 10 for all classifiers")
    if not df["mean"].between(-AUC_TOL, 1 + AUC_TOL).all() or (df["std"] < 0).any() or (df["range"] < 0).any():
        failures.append("stability contains invalid mean/std/range values")
    return failures


def compare_with_reference(truth_df: pd.DataFrame, ref_path: Path) -> tuple[float, list[str]]:
    ref_df = pd.read_csv(ref_path, dtype={"n_sub": str})
    merged = truth_df.merge(
        ref_df, on=["dataset_id", "classifier_id", "n_sub"], suffixes=("_ours", "_ref"), how="outer"
    )
    failures: list[str] = []
    if merged["true_auc_ours"].isna().any() or merged["true_auc_ref"].isna().any():
        failures.append("reference truth comparison has unmatched rows")
        return float("nan"), failures

    merged["diff"] = merged["true_auc_ours"] - merged["true_auc_ref"]
    merged["abs_diff"] = merged["diff"].abs()
    order_map = {str(n): i for i, n in enumerate(ALL_N_SUB)}
    order_map["asymptotic"] = len(ALL_N_SUB)
    merged["_ord"] = merged["n_sub"].map(order_map)
    merged = merged.sort_values(["_ord", "classifier_id"]).drop(columns=["_ord"])

    print("\n--- Synthetic Truth Validation vs reference_truth_v2.csv ---")
    print(f"{'n_sub':<11} {'clf':<8} {'ours':>9} {'ref':>9} {'diff':>10} {'|diff|':>9}")
    for _, r in merged.iterrows():
        print(
            f"{r['n_sub']:<11} {r['classifier_id']:<8} "
            f"{r['true_auc_ours']:>9.6f} {r['true_auc_ref']:>9.6f} "
            f"{r['diff']:>+10.6f} {r['abs_diff']:>9.6f}"
        )
    max_idx = merged["abs_diff"].idxmax()
    worst = merged.loc[max_idx]
    max_diff = float(worst["abs_diff"])
    print(
        f"Max |diff| = {max_diff:.6f} at (n_sub={worst['n_sub']}, classifier_id={worst['classifier_id']})"
    )
    if max_diff > 0.025:
        failures.append(f"max |diff| vs reference_truth_v2.csv is {max_diff:.6f} (> 0.025)")
    elif max_diff > 0.01:
        print(f"NOTE: max |diff| = {max_diff:.6f} (> 0.01, <= 0.025 — within finite-sample replicate variance)")
    return max_diff, failures


def default_csv_path(dataset_id: str, filename: str) -> Path:
    nested = Path("results") / dataset_id / filename
    return nested if nested.exists() else Path(filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Component B Week 3 output files.")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--results", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--stability", default=None)
    parser.add_argument("--skipped-n-sub", type=int, nargs="*", default=[])
    parser.add_argument("--reference-truth", default=None)
    args = parser.parse_args()

    res_path = Path(args.results) if args.results else default_csv_path(args.dataset_id, f"results_{args.dataset_id}.csv")
    truth_path = Path(args.truth) if args.truth else default_csv_path(args.dataset_id, f"truth_{args.dataset_id}.csv")
    stab_path = Path(args.stability) if args.stability else default_csv_path(args.dataset_id, f"stability_{args.dataset_id}.csv")

    skipped = set(args.skipped_n_sub)
    surviving = [n for n in ALL_N_SUB if n not in skipped]

    failures: list[str] = []
    failures.extend(check_results(res_path, args.dataset_id, surviving))
    truth_failures, truth_df = check_truth(truth_path, args.dataset_id, surviving)
    failures.extend(truth_failures)
    failures.extend(check_stability(stab_path))

    if args.reference_truth:
        _, ref_failures = compare_with_reference(truth_df, Path(args.reference_truth))
        failures.extend(ref_failures)

    if failures:
        print(f"\nFAIL ({args.dataset_id}) — {len(failures)} problem(s):")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)

    n_res = sum(1 for _ in res_path.open()) - 1
    print(
        f"\nPASS — {args.dataset_id}: results={n_res} rows, truth={len(truth_df)} rows, stability=6 rows."
    )


if __name__ == "__main__":
    main()
