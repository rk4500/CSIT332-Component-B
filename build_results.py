# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "numpy",
#     "scikit-learn",
# ]
# ///
"""
Component B — experiment runner.

Draws a stratified sample of n_sub rows from synthetic_pilot.csv, evaluates
the six fixed classifiers by 5-fold stratified cross-validation, and writes
one row per (n_sub, replicate_id, classifier_id, fold_id) to results.csv.

Run: uv run build_results.py
"""
import csv

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "synthetic_pilot.csv"
OUT_PATH = "results.csv"
DATASET_ID = "synthetic_pilot"
PROTOCOL_ID = "cv5"
N_SUB_LIST = [50, 100, 200, 500]
N_REPLICATES = 100
N_FOLDS = 5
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
    """Stratified sample of n_sub row indices, preserving the dataset's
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


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X_full = df[FEATURE_COLS].to_numpy()
    y_full = df["y"].to_numpy()

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["dataset_id", "protocol_id", "n_sub", "replicate_id", "classifier_id", "fold_id", "auc"]
        )

        for n_sub in N_SUB_LIST:
            for replicate_id in range(1, N_REPLICATES + 1):
                seed = seed_for(n_sub, replicate_id)
                rng = np.random.default_rng(seed)

                sample_idx = stratified_sample_indices(y_full, n_sub, rng)
                X, y = X_full[sample_idx], y_full[sample_idx]

                skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed % (2**32 - 1))
                fold_of = np.empty(len(y), dtype=int)
                for fold_id, (_, test_idx) in enumerate(skf.split(X, y), start=1):
                    fold_of[test_idx] = fold_id

                for clf_id, clf in CLASSIFIERS.items():
                    for fold_id in range(1, N_FOLDS + 1):
                        test_mask = fold_of == fold_id
                        train_mask = ~test_mask

                        clf.fit(X[train_mask], y[train_mask])
                        proba = clf.predict_proba(X[test_mask])[:, list(clf.classes_).index(1)]
                        auc = roc_auc_score(y[test_mask], proba)

                        writer.writerow(
                            [DATASET_ID, PROTOCOL_ID, n_sub, replicate_id, clf_id, fold_id, auc]
                        )

    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
