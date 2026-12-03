# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "numpy",
#     "scikit-learn",
#     "joblib",
# ]
# ///
"""
Component B — experiment runner (Week 3: three protocols, real datasets).

1. Loads a clean dataset CSV (features + binary target `y`) and Component A's
   committed frozen 70/30 split (.json or .csv). Never regenerates the split.
2. Caps frozen test evaluation at 10,000 stratified rows (seed=332) if larger.
3. Skips any sample size n_sub whose expected positives round(n_sub * prev) < 5.
4. For each surviving n_sub in [50, 100, 200, 500, 1000, 2000]:
   Draws 100 deterministic stratified samples from the study pool seeded by
   (dataset_id, n_sub, replicate_id) and evaluates three paired protocols:
     - split80:   1 stratified 80/20 split (replicates 1..100)
     - cv5:       stratified 5-fold CV (replicates 1..100)
     - repcv5x10: 10x repeated stratified 5-fold CV (replicates 1..50, n_sub<=500;
                  repeat 1 reuses the cv5 fits directly)
   Truth arm: for replicates 1..50, scores the 5 cv5 fold fits on the frozen
   test set and averages per replicate, then across replicates -> truth_<id>.csv.
5. Asymptotic row: 10 stratified fits on min(20,000, round(0.9 * pool_size))
   pool rows, scored on the frozen test set -> truth_<id>.csv + stability_<id>.csv.

Single-threaded BLAS/OpenMP and RandomForestClassifier(n_jobs=1) ensure bit-for-bit
determinism while parallelizing replicates across processes via joblib.
"""
import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_var] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

N_SUB_LIST = [50, 100, 200, 500, 1000, 2000]
N_REPLICATES = 100
N_TRUTH_REPLICATES = 50
N_REPCV_REPLICATES = 50
N_REPCV_MAX_N_SUB = 500
N_REPCV_REPEATS = 10
N_FOLDS = 5
MIN_POSITIVES = 5
TEST_CAP_SIZE = 10_000
TEST_CAP_SEED = 332
N_ASYMPTOTIC_FITS = 10
ASYMPTOTIC_CAP = 20_000
ASYMPTOTIC_FRACTION = 0.9

CLASSIFIER_IDS = ["logreg", "knn", "dtree", "svm", "rf", "gb"]


def make_classifiers() -> dict[str, Pipeline]:
    """Return fresh classifier pipelines with StandardScaler inside each fold."""
    return {
        "logreg": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=0))]
        ),
        "knn": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=1))]
        ),
        "dtree": Pipeline(
            [("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=5, random_state=0))]
        ),
        "svm": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=0))]
        ),
        "rf": Pipeline(
            [("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1))]
        ),
        "gb": Pipeline(
            [("scaler", StandardScaler()), ("clf", HistGradientBoostingClassifier(max_iter=100, random_state=0))]
        ),
    }


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_uint32(*parts: object) -> int:
    """Deterministic 32-bit unsigned seed from arbitrary stringifiable parts."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def rng_for_draw(dataset_id: str, n_sub: int, replicate_id: int) -> np.random.Generator:
    """Deterministic numpy Generator derived from (dataset_id, n_sub, replicate_id)."""
    payload = f"{dataset_id}|{n_sub}|{replicate_id}|draw".encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return np.random.default_rng(np.random.SeedSequence(entropy))


def stratified_sample_indices(y_pool: np.ndarray, n_sub: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified sample of n_sub indices from pool, preserving class balance."""
    pos_idx = np.flatnonzero(y_pool == 1)
    neg_idx = np.flatnonzero(y_pool == 0)
    pos_frac = len(pos_idx) / len(y_pool)
    n_pos = int(round(n_sub * pos_frac))
    n_pos = max(1, min(n_pos, n_sub - 1))
    n_neg = n_sub - n_pos
    chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    idx = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(idx)
    return idx


def score_auc(clf_id: str, pipe: Pipeline, X: np.ndarray, y: np.ndarray) -> float:
    """Score AUC using decision_function for SVM and predict_proba otherwise."""
    classes = list(pipe.classes_)
    if clf_id == "svm":
        scores = pipe.decision_function(X)
        if len(classes) == 2 and classes[1] != 1:
            scores = -scores
    else:
        scores = pipe.predict_proba(X)[:, classes.index(1)]
    return float(roc_auc_score(y, scores))


def load_split(split_path: Path, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Load Component A's committed split (.json or .csv) and validate coverage."""
    if split_path.suffix.lower() == ".json":
        with split_path.open("r") as fh:
            data = json.load(fh)
        pool_idx = np.sort(np.asarray(data["pool_idx"], dtype=int))
        test_idx = np.sort(np.asarray(data["test_idx"], dtype=int))
    elif split_path.suffix.lower() == ".csv":
        sdf = pd.read_csv(split_path)
        pool_idx = np.sort(sdf.loc[sdf["split"] == "pool", "row_index"].to_numpy(dtype=int))
        test_idx = np.sort(sdf.loc[sdf["split"] == "test", "row_index"].to_numpy(dtype=int))
    else:
        raise ValueError(f"Unsupported split file format: {split_path}")

    if len(pool_idx) + len(test_idx) != n_rows:
        raise ValueError(
            f"Split size mismatch: pool({len(pool_idx)}) + test({len(test_idx)}) != {n_rows}"
        )
    if len(np.intersect1d(pool_idx, test_idx)) != 0:
        raise ValueError("Split pool_idx and test_idx overlap")
    combined = np.sort(np.concatenate([pool_idx, test_idx]))
    if not np.array_equal(combined, np.arange(n_rows)):
        raise ValueError("Split indices do not exactly cover 0..n_rows-1")
    return pool_idx, test_idx


def run_one_replicate(
    dataset_id: str,
    n_sub: int,
    replicate_id: int,
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    X_test_eval: np.ndarray | None,
    y_test_eval: np.ndarray | None,
) -> tuple[list[tuple], dict[str, float] | None]:
    """Execute split80, cv5, repcv5x10 (when applicable), and truth arm for one replicate."""
    rows: list[tuple] = []
    with_truth = replicate_id <= N_TRUTH_REPLICATES
    with_repcv = (replicate_id <= N_REPCV_REPLICATES) and (n_sub <= N_REPCV_MAX_N_SUB)

    # 1. split80: one stratified 80/20 split on the drawn sample
    sub_indices = np.arange(len(y_sub))
    tr_idx, te_idx = train_test_split(
        sub_indices,
        test_size=0.20,
        stratify=y_sub,
        random_state=seed_uint32(dataset_id, n_sub, replicate_id, "split80"),
    )
    clfs_split80 = make_classifiers()
    for clf_id in CLASSIFIER_IDS:
        pipe = clfs_split80[clf_id]
        pipe.fit(X_sub[tr_idx], y_sub[tr_idx])
        auc = score_auc(clf_id, pipe, X_sub[te_idx], y_sub[te_idx])
        rows.append((dataset_id, "split80", n_sub, replicate_id, clf_id, 1, 1, auc))

    # 2. cv5 (plus truth arm on replicates 1..50, and repcv5x10 repeat 1 reuse)
    skf_cv5 = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=seed_uint32(dataset_id, n_sub, replicate_id, "cv5", 1),
    )
    cv5_splits = list(skf_cv5.split(X_sub, y_sub))
    truth_acc: dict[str, list[float]] = {clf_id: [] for clf_id in CLASSIFIER_IDS}

    for fold_id, (train_idx, val_idx) in enumerate(cv5_splits, start=1):
        clfs_fold = make_classifiers()
        for clf_id in CLASSIFIER_IDS:
            pipe = clfs_fold[clf_id]
            pipe.fit(X_sub[train_idx], y_sub[train_idx])
            auc = score_auc(clf_id, pipe, X_sub[val_idx], y_sub[val_idx])
            rows.append((dataset_id, "cv5", n_sub, replicate_id, clf_id, 1, fold_id, auc))
            if with_repcv:
                rows.append((dataset_id, "repcv5x10", n_sub, replicate_id, clf_id, 1, fold_id, auc))
            if with_truth and X_test_eval is not None and y_test_eval is not None:
                truth_acc[clf_id].append(score_auc(clf_id, pipe, X_test_eval, y_test_eval))

    rep_truth: dict[str, float] | None = None
    if with_truth:
        rep_truth = {clf_id: float(np.mean(truth_acc[clf_id])) for clf_id in CLASSIFIER_IDS}

    # 3. repcv5x10 repeats 2..10 (replicates 1..50, n_sub <= 500)
    if with_repcv:
        for repeat_id in range(2, N_REPCV_REPEATS + 1):
            skf_rep = StratifiedKFold(
                n_splits=N_FOLDS,
                shuffle=True,
                random_state=seed_uint32(dataset_id, n_sub, replicate_id, "repcv5x10", repeat_id),
            )
            for fold_id, (train_idx, val_idx) in enumerate(skf_rep.split(X_sub, y_sub), start=1):
                clfs_rep = make_classifiers()
                for clf_id in CLASSIFIER_IDS:
                    pipe = clfs_rep[clf_id]
                    pipe.fit(X_sub[train_idx], y_sub[train_idx])
                    auc = score_auc(clf_id, pipe, X_sub[val_idx], y_sub[val_idx])
                    rows.append((dataset_id, "repcv5x10", n_sub, replicate_id, clf_id, repeat_id, fold_id, auc))

    return rows, rep_truth


def run_one_asymptotic_fit(
    dataset_id: str,
    fit_id: int,
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    X_test_eval: np.ndarray,
    y_test_eval: np.ndarray,
) -> list[dict]:
    clfs = make_classifiers()
    out = []
    for clf_id in CLASSIFIER_IDS:
        pipe = clfs[clf_id]
        pipe.fit(X_sub, y_sub)
        auc = score_auc(clf_id, pipe, X_test_eval, y_test_eval)
        out.append({"classifier_id": clf_id, "fit_id": fit_id, "auc": auc})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Component B Week 3 Experiment Runner")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--data-csv", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--expected-md5", default=None)
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--n-sub", type=int, nargs="*", default=None, help="Optional subset of sample sizes for testing")
    parser.add_argument("--skip-asymptotic", action="store_true", help="Skip asymptotic fits (for quick testing)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dataset_id = args.dataset_id
    data_path = Path(args.data_csv)
    split_path = Path(args.split_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    actual_md5 = compute_md5(data_path)
    md5_match: bool | None = None
    if args.expected_md5 is not None:
        md5_match = actual_md5 == args.expected_md5
        status = "MATCH" if md5_match else f"MISMATCH (expected {args.expected_md5}, got {actual_md5})"
        log(f"{dataset_id}: CSV MD5 {actual_md5} -> {status}")
    else:
        log(f"{dataset_id}: CSV MD5 {actual_md5}")

    df = pd.read_csv(data_path)
    if "y" not in df.columns:
        raise ValueError(f"Target column 'y' missing from {data_path}")
    feature_cols = [c for c in df.columns if c != "y"]
    if df.isna().any().any():
        raise ValueError(f"Dataset {data_path} contains missing values")

    X_full = df[feature_cols].to_numpy(dtype=np.float64)
    y_full = df["y"].to_numpy(dtype=int)
    if not set(np.unique(y_full)).issubset({0, 1}):
        raise ValueError(f"Target y must be binary {{0, 1}}, found {np.unique(y_full)}")

    pool_idx, test_idx = load_split(split_path, len(df))
    X_pool, y_pool = X_full[pool_idx], y_full[pool_idx]
    pool_prev = float(y_pool.mean())

    if len(test_idx) > TEST_CAP_SIZE:
        test_eval_idx, _ = train_test_split(
            test_idx,
            train_size=TEST_CAP_SIZE,
            stratify=y_full[test_idx],
            random_state=TEST_CAP_SEED,
        )
        test_eval_idx = np.sort(test_eval_idx)
        test_cap_seed: int | None = TEST_CAP_SEED
    else:
        test_eval_idx = test_idx
        test_cap_seed = None

    X_test_eval, y_test_eval = X_full[test_eval_idx], y_full[test_eval_idx]
    log(
        f"{dataset_id}: rows={len(df)}, features={len(feature_cols)}, pool={len(pool_idx)} "
        f"(prev={pool_prev:.4f}), test={len(test_idx)}, test_eval={len(test_eval_idx)}"
    )

    requested_n_sub = args.n_sub if args.n_sub else N_SUB_LIST
    surviving_n_sub: list[int] = []
    skipped_cells: list[dict] = []
    for n_sub in requested_n_sub:
        expected_pos = int(round(n_sub * pool_prev))
        expected_neg = n_sub - expected_pos
        if expected_pos < MIN_POSITIVES:
            reason = f"expected positives round({n_sub} * {pool_prev:.6f}) = {expected_pos} < {MIN_POSITIVES}"
            skipped_cells.append(
                {
                    "dataset_id": dataset_id,
                    "n_sub": n_sub,
                    "expected_positives": expected_pos,
                    "pool_prevalence": round(pool_prev, 6),
                    "reason": reason,
                }
            )
            log(f"{dataset_id}: SKIP n_sub={n_sub} ({reason})")
        elif expected_neg < MIN_POSITIVES:
            reason = f"expected negatives = {expected_neg} < {MIN_POSITIVES}"
            skipped_cells.append(
                {
                    "dataset_id": dataset_id,
                    "n_sub": n_sub,
                    "expected_positives": expected_pos,
                    "pool_prevalence": round(pool_prev, 6),
                    "reason": reason,
                }
            )
            log(f"{dataset_id}: SKIP n_sub={n_sub} ({reason})")
        elif n_sub > len(pool_idx):
            reason = f"n_sub={n_sub} exceeds pool size {len(pool_idx)}"
            skipped_cells.append(
                {
                    "dataset_id": dataset_id,
                    "n_sub": n_sub,
                    "expected_positives": expected_pos,
                    "pool_prevalence": round(pool_prev, 6),
                    "reason": reason,
                }
            )
            log(f"{dataset_id}: SKIP n_sub={n_sub} ({reason})")
        else:
            surviving_n_sub.append(n_sub)

    all_rows: list[tuple] = []
    truth_acc: dict[tuple[int, str], list[float]] = {}

    for n_sub in surviving_n_sub:
        t_n = time.perf_counter()
        tasks = []
        for replicate_id in range(1, N_REPLICATES + 1):
            rng = rng_for_draw(dataset_id, n_sub, replicate_id)
            sub_idx = stratified_sample_indices(y_pool, n_sub, rng)
            X_sub = X_pool[sub_idx]
            y_sub = y_pool[sub_idx]
            with_truth = replicate_id <= N_TRUTH_REPLICATES
            tasks.append(
                joblib.delayed(run_one_replicate)(
                    dataset_id,
                    n_sub,
                    replicate_id,
                    X_sub,
                    y_sub,
                    X_test_eval if with_truth else None,
                    y_test_eval if with_truth else None,
                )
            )

        results = joblib.Parallel(n_jobs=args.n_jobs, backend="loky")(tasks)
        for rep_rows, rep_truth in results:
            all_rows.extend(rep_rows)
            if rep_truth is not None:
                for clf_id, val in rep_truth.items():
                    truth_acc.setdefault((n_sub, clf_id), []).append(val)

        log(f"{dataset_id}: finished n_sub={n_sub} ({N_REPLICATES} replicates) in {time.perf_counter() - t_n:.1f}s")

    # Sort canonically so output is byte-identical regardless of n_jobs
    all_rows.sort(key=lambda r: (r[1], r[2], r[3], r[4], r[5], r[6]))
    results_path = out_dir / f"results_{dataset_id}.csv"
    with results_path.open("w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            ["dataset_id", "protocol_id", "n_sub", "replicate_id", "classifier_id", "repeat_id", "fold_id", "auc"]
        )
        writer.writerows(all_rows)
    log(f"{dataset_id}: wrote {results_path} ({len(all_rows)} rows)")

    if not args.skip_asymptotic:
        t_asym = time.perf_counter()
        n_asym = min(ASYMPTOTIC_CAP, int(round(ASYMPTOTIC_FRACTION * len(y_pool))))
        pool_arange = np.arange(len(y_pool))
        asym_tasks = []
        for fit_id in range(1, N_ASYMPTOTIC_FITS + 1):
            seed = seed_uint32(dataset_id, "asymptotic", fit_id)
            sub_idx, _ = train_test_split(pool_arange, train_size=n_asym, stratify=y_pool, random_state=seed)
            asym_tasks.append(
                joblib.delayed(run_one_asymptotic_fit)(
                    dataset_id,
                    fit_id,
                    X_pool[sub_idx],
                    y_pool[sub_idx],
                    X_test_eval,
                    y_test_eval,
                )
            )
        asym_results = joblib.Parallel(n_jobs=min(args.n_jobs, N_ASYMPTOTIC_FITS), backend="loky")(asym_tasks)
        asym_rows = [item for sublist in asym_results for item in sublist]
        asym_df = pd.DataFrame(asym_rows)
        log(f"{dataset_id}: finished {N_ASYMPTOTIC_FITS} asymptotic fits (n_asym={n_asym}) in {time.perf_counter() - t_asym:.1f}s")

        # stability_<dataset_id>.csv
        g = asym_df.groupby("classifier_id")["auc"]
        stab = pd.DataFrame(
            {"mean": g.mean(), "std": g.std(ddof=1), "range": g.max() - g.min(), "n_fits": g.size()}
        ).loc[CLASSIFIER_IDS]
        stab.index.name = "classifier_id"
        stability_path = out_dir / f"stability_{dataset_id}.csv"
        stab.to_csv(stability_path, lineterminator="\n")
        log(f"{dataset_id}: wrote {stability_path}")

        # truth_<dataset_id>.csv
        truth_rows = []
        for clf_id in CLASSIFIER_IDS:
            for n_sub in surviving_n_sub:
                vals = truth_acc[(n_sub, clf_id)]
                assert len(vals) == N_TRUTH_REPLICATES
                truth_rows.append([dataset_id, clf_id, str(n_sub), float(np.mean(vals))])
            asym_mean = float(asym_df.loc[asym_df["classifier_id"] == clf_id, "auc"].mean())
            truth_rows.append([dataset_id, clf_id, "asymptotic", asym_mean])

        truth_df = pd.DataFrame(truth_rows, columns=["dataset_id", "classifier_id", "n_sub", "true_auc"])
        truth_path = out_dir / f"truth_{dataset_id}.csv"
        truth_df.to_csv(truth_path, index=False, lineterminator="\n")
        log(f"{dataset_id}: wrote {truth_path} ({len(truth_df)} rows)")

        # Summary of best classifier at each sample size
        best_by_size = []
        for n_key in [str(n) for n in surviving_n_sub] + ["asymptotic"]:
            sub = truth_df[truth_df["n_sub"] == n_key].sort_values("true_auc", ascending=False)
            best_row = sub.iloc[0]
            runner_row = sub.iloc[1]
            best_by_size.append(
                {
                    "n_sub": n_key,
                    "best": best_row["classifier_id"],
                    "best_auc": round(float(best_row["true_auc"]), 6),
                    "runner_up": runner_row["classifier_id"],
                    "runner_up_auc": round(float(runner_row["true_auc"]), 6),
                    "gap": round(float(best_row["true_auc"] - runner_row["true_auc"]), 6),
                }
            )

        elapsed = time.perf_counter() - t0
        meta = {
            "dataset_id": dataset_id,
            "elapsed_seconds": round(elapsed, 2),
            "n_jobs": args.n_jobs,
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "data_csv": str(data_path),
            "split_file": str(split_path),
            "actual_md5": actual_md5,
            "expected_md5": args.expected_md5,
            "md5_match": md5_match,
            "n_rows": int(len(df)),
            "n_features": int(len(feature_cols)),
            "n_pool": int(len(pool_idx)),
            "n_test": int(len(test_idx)),
            "n_test_eval": int(len(test_eval_idx)),
            "test_cap_seed": test_cap_seed,
            "pool_prevalence": round(pool_prev, 6),
            "n_asym": int(n_asym),
            "surviving_n_sub": surviving_n_sub,
            "skipped_cells": skipped_cells,
            "results_rows": int(len(all_rows)),
            "best_by_size": best_by_size,
        }
        meta_path = out_dir / f"run_meta_{dataset_id}.json"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        log(f"{dataset_id}: ALL DONE in {elapsed:.1f}s -> {meta_path}")


if __name__ == "__main__":
    main()
