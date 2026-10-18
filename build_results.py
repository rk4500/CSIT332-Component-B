# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "numpy",
#     "scikit-learn",
# ]
# ///
"""
Component B — experiment runner (Week 2: study arm + truth arm).

1. Splits synthetic_pilot.csv once into a 70% study pool and a 30% frozen test
   set (stratified, fixed seed). Nothing ever trains on the frozen set.
2. Study arm: for each (n_sub, replicate_id) draws a stratified sample from the
   pool, builds 5 stratified folds, fits each of the six classifiers on each
   fold's training part and scores AUC on the held-out fold -> results.csv.
3. Truth arm: the *same* fits (identical training rows) are also scored on the
   frozen test set. For replicates 1..N_TRUTH_REPLICATES, the five fold-fit AUCs
   are averaged per replicate, then averaged over replicates -> truth.csv.
4. Asymptotic row: each classifier is fitted N_ASYMPTOTIC_FITS times on random
   90% subsets of the pool and scored on the frozen set. Mean goes to truth.csv
   (n_sub = "asymptotic"); std and range go to stability.csv.

Run: uv run build_results.py
"""
import csv
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "synthetic_pilot.csv"
OUT_PATH = "results.csv"
TRUTH_PATH = "truth.csv"
STABILITY_PATH = "stability.csv"
ASYMPTOTIC_FITS_PATH = "asymptotic_fits.csv"
SPLIT_PATH = "split_indices.csv"
DATASET_ID = "synthetic_pilot"
PROTOCOL_ID = "cv5"
N_SUB_LIST = [50, 100, 200, 500]
N_REPLICATES = 100
N_TRUTH_REPLICATES = 50
N_FOLDS = 5
N_ASYMPTOTIC_FITS = 10
ASYMPTOTIC_FRACTION = 0.9
TEST_SIZE = 6000
SPLIT_SEED = 332
FEATURE_COLS = [f"f{i}" for i in range(1, 11)]

CLASSIFIERS = {
    "logreg": LogisticRegression(C=1.0, max_iter=1000, random_state=0),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "dtree": DecisionTreeClassifier(max_depth=5, random_state=0),
    "svm": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0),
    "rf": RandomForestClassifier(n_estimators=100, random_state=0),
    "gb": HistGradientBoostingClassifier(max_iter=100, random_state=0),
}


def seed_for(n_sub: int, replicate_id: int) -> int:
    """Deterministic seed derived from (n_sub, replicate_id) — same pair
    always yields the same seed, on any machine, independent of run order."""
    return int(np.random.SeedSequence([n_sub, replicate_id]).generate_state(1)[0])


def stratified_sample_indices(y: np.ndarray, n_sub: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified sample of n_sub row indices, preserving the pool's
    class balance (within rounding), both classes always represented."""
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    pos_frac = len(pos_idx) / len(y)
    n_pos = int(round(n_sub * pos_frac))
    n_pos = max(1, min(n_pos, n_sub - 1))
    n_neg = n_sub - n_pos
    chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    idx = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(idx)
    return idx


def positive_proba(clf, X: np.ndarray) -> np.ndarray:
    return clf.predict_proba(X)[:, list(clf.classes_).index(1)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def run_grid(X_pool, y_pool, X_test, y_test) -> dict:
    """Study arm + truth arm in one pass. Returns {(n_sub, clf_id): [per-replicate
    mean frozen-test AUC]} for replicates 1..N_TRUTH_REPLICATES."""
    truth_acc: dict = {}

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["dataset_id", "protocol_id", "n_sub", "replicate_id", "classifier_id", "fold_id", "auc"]
        )

        for n_sub in N_SUB_LIST:
            for replicate_id in range(1, N_REPLICATES + 1):
                seed = seed_for(n_sub, replicate_id)
                rng = np.random.default_rng(seed)

                sample_idx = stratified_sample_indices(y_pool, n_sub, rng)
                X, y = X_pool[sample_idx], y_pool[sample_idx]

                skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed % (2**32 - 1))
                fold_of = np.empty(len(y), dtype=int)
                for fold_id, (_, test_idx) in enumerate(skf.split(X, y), start=1):
                    fold_of[test_idx] = fold_id

                with_truth = replicate_id <= N_TRUTH_REPLICATES

                for clf_id, clf in CLASSIFIERS.items():
                    frozen_aucs = []
                    for fold_id in range(1, N_FOLDS + 1):
                        test_mask = fold_of == fold_id
                        train_mask = ~test_mask

                        clf.fit(X[train_mask], y[train_mask])
                        auc = roc_auc_score(y[test_mask], positive_proba(clf, X[test_mask]))
                        writer.writerow(
                            [DATASET_ID, PROTOCOL_ID, n_sub, replicate_id, clf_id, fold_id, auc]
                        )

                        if with_truth:
                            frozen_aucs.append(roc_auc_score(y_test, positive_proba(clf, X_test)))

                    if with_truth:
                        truth_acc.setdefault((n_sub, clf_id), []).append(float(np.mean(frozen_aucs)))

                if replicate_id % 10 == 0:
                    log(f"n_sub={n_sub} replicate {replicate_id}/{N_REPLICATES}")

    return truth_acc


def run_asymptotic(X_pool, y_pool, X_test, y_test) -> pd.DataFrame:
    """Each classifier fitted N_ASYMPTOTIC_FITS times on a random stratified 90%
    subset of the pool, scored on the frozen set."""
    rows = []
    pool_idx = np.arange(len(y_pool))
    for fit_id in range(1, N_ASYMPTOTIC_FITS + 1):
        seed = int(np.random.SeedSequence([0, fit_id]).generate_state(1)[0]) % (2**32 - 1)
        sub_idx, _ = train_test_split(
            pool_idx, train_size=ASYMPTOTIC_FRACTION, stratify=y_pool, random_state=seed
        )
        for clf_id, clf in CLASSIFIERS.items():
            clf.fit(X_pool[sub_idx], y_pool[sub_idx])
            auc = roc_auc_score(y_test, positive_proba(clf, X_test))
            rows.append({"classifier_id": clf_id, "fit_id": fit_id, "auc": auc})
        log(f"asymptotic fit {fit_id}/{N_ASYMPTOTIC_FITS}")
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X_full = df[FEATURE_COLS].to_numpy()
    y_full = df["y"].to_numpy()

    all_idx = np.arange(len(df))
    pool_idx, test_idx = train_test_split(
        all_idx, test_size=TEST_SIZE, stratify=y_full, random_state=SPLIT_SEED
    )
    pool_idx, test_idx = np.sort(pool_idx), np.sort(test_idx)
    split = np.full(len(df), "pool", dtype=object)
    split[test_idx] = "test"
    pd.DataFrame({"row_index": all_idx, "split": split}).to_csv(SPLIT_PATH, index=False)
    log(f"split seed={SPLIT_SEED}: pool={len(pool_idx)} (prev {y_full[pool_idx].mean():.4f}), "
        f"frozen test={len(test_idx)} (prev {y_full[test_idx].mean():.4f})")

    X_pool, y_pool = X_full[pool_idx], y_full[pool_idx]
    X_test, y_test = X_full[test_idx], y_full[test_idx]

    truth_acc = run_grid(X_pool, y_pool, X_test, y_test)
    log(f"wrote {OUT_PATH}")

    asym = run_asymptotic(X_pool, y_pool, X_test, y_test)
    asym.to_csv(ASYMPTOTIC_FITS_PATH, index=False)

    truth_rows = []
    for clf_id in CLASSIFIERS:
        for n_sub in N_SUB_LIST:
            vals = truth_acc[(n_sub, clf_id)]
            assert len(vals) == N_TRUTH_REPLICATES
            truth_rows.append([DATASET_ID, clf_id, n_sub, float(np.mean(vals))])
        truth_rows.append([DATASET_ID, clf_id, "asymptotic", float(asym.loc[asym.classifier_id == clf_id, "auc"].mean())])
    pd.DataFrame(truth_rows, columns=["dataset_id", "classifier_id", "n_sub", "true_auc"]).to_csv(
        TRUTH_PATH, index=False
    )
    log(f"wrote {TRUTH_PATH}")

    g = asym.groupby("classifier_id")["auc"]
    stab = pd.DataFrame(
        {"mean": g.mean(), "std": g.std(ddof=1), "range": g.max() - g.min(), "n_fits": g.size()}
    ).loc[list(CLASSIFIERS)]
    stab.index.name = "classifier_id"
    stab.to_csv(STABILITY_PATH)
    log(f"wrote {STABILITY_PATH}")
    print(stab.to_string())


if __name__ == "__main__":
    main()
