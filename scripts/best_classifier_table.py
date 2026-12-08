"""
Task 2 (Week 4): the genuinely best classifier per dataset and sample size.

For each real dataset in datasets.csv (synthetic_pilot excluded) reads
results/<id>/truth_<id>.csv and takes, at every n_sub and at "asymptotic",
the classifier with the highest true AUC, the runner-up and the gap.
Then counts the datasets whose best classifier at n = 100 differs from the
asymptotic best. Datasets whose n = 100 cell was skipped (fewer than 5
expected positives) are reported as N/A and left out of the count.

Writes:
  analysis/best_classifier_by_size.csv   one row per (dataset, n_sub)
  analysis/best_classifier_table.md      wide table + the count
"""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIZES = ["50", "100", "200", "500", "1000", "2000", "asymptotic"]
OUT = ROOT / "analysis"
TIE_TOL = 0.005


def main() -> None:
    with open(ROOT / "datasets.csv", newline="") as fh:
        registry = [r for r in csv.DictReader(fh) if r["source"] != "local"]

    rows = []
    for reg in registry:
        ds = reg["dataset_id"]
        path = ROOT / "results" / ds / f"truth_{ds}.csv"
        if not path.exists():
            print(f"missing {path}, skipping {ds}")
            continue
        truth = pd.read_csv(path, dtype={"n_sub": str})
        for n in SIZES:
            cell = truth[truth["n_sub"] == n].sort_values("true_auc", ascending=False)
            if cell.empty:
                rows.append({"dataset_id": ds, "prevalence": float(reg["prevalence"]), "n_sub": n,
                             "best": "skipped", "best_auc": None, "runner_up": None,
                             "runner_up_auc": None, "gap": None})
                continue
            best, second = cell.iloc[0], cell.iloc[1]
            rows.append({"dataset_id": ds, "prevalence": float(reg["prevalence"]), "n_sub": n,
                         "best": best["classifier_id"], "best_auc": round(best["true_auc"], 6),
                         "runner_up": second["classifier_id"],
                         "runner_up_auc": round(second["true_auc"], 6),
                         "gap": round(best["true_auc"] - second["true_auc"], 6)})

    long = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    long.to_csv(OUT / "best_classifier_by_size.csv", index=False)

    def cell(ds: str, n: str) -> pd.Series:
        return long[(long["dataset_id"] == ds) & (long["n_sub"] == n)].iloc[0]

    lines = [
        "| dataset | prev. | " + " | ".join(f"n={n}" if n != "asymptotic" else "asymptotic" for n in SIZES)
        + " | best at 100 ≠ asymptotic? |",
        "|---|---:|" + "---|" * len(SIZES) + "---|",
    ]
    differ, compared, na = [], [], []
    for ds in long["dataset_id"].unique():
        parts = []
        for n in SIZES:
            c = cell(ds, n)
            parts.append("—" if c["best"] == "skipped" else f"{c['best']} (+{c['gap']:.3f})")
        b100, basym = cell(ds, "100")["best"], cell(ds, "asymptotic")["best"]
        if b100 == "skipped":
            verdict = "N/A (n=100 skipped)"
            na.append(ds)
        else:
            compared.append(ds)
            if b100 != basym:
                differ.append(ds)
                verdict = f"**yes** ({b100} → {basym})"
            else:
                verdict = "no"
        prev = cell(ds, "100")["prevalence"]
        lines.append(f"| {ds} | {prev:.3f} | " + " | ".join(parts) + f" | {verdict} |")

    summary = [
        "# Best classifier by sample size (truth arm)",
        "",
        "Each cell: the classifier with the highest true AUC on the frozen test set,",
        "with its margin over the runner-up in brackets. `—` = cell skipped",
        "(fewer than 5 expected positives). Source: `results/<id>/truth_<id>.csv`.",
        "",
        *lines,
        "",
        f"**Best classifier at n = 100 differs from the asymptotic best on "
        f"{len(differ)} of {len(compared)} datasets** "
        f"({', '.join(differ) if differ else 'none'}).",
    ]
    if na:
        summary.append(f"Not counted, n = 100 skipped for low prevalence: {', '.join(na)}.")

    # Robustness: an asymptotic winner that leads by less than the truth arm's
    # tolerance (0.005 AUC) is a near-tie, not a clear change of winner.
    clear = [ds for ds in compared if cell(ds, "asymptotic")["gap"] >= TIE_TOL]
    clear_differ = [ds for ds in clear if ds in differ]
    ties = [ds for ds in compared if ds not in clear]
    summary += [
        "",
        f"Restricted to datasets whose asymptotic winner leads by at least {TIE_TOL} AUC "
        f"(the truth arm's tolerance), the best classifier at n = 100 differs on "
        f"**{len(clear_differ)} of {len(clear)}** ({', '.join(clear_differ) or 'none'}). "
        f"Asymptotic near-ties (lead < {TIE_TOL}): {', '.join(ties) or 'none'}.",
    ]
    # Strictest version: both winners clear of their runner-up by the tolerance.
    both = [ds for ds in clear if cell(ds, "100")["gap"] >= TIE_TOL]
    both_differ = [ds for ds in both if ds in differ]
    summary += [
        "",
        f"Requiring both the n = 100 winner and the asymptotic winner to lead by at least "
        f"{TIE_TOL}, it differs on **{len(both_differ)} of {len(both)}** "
        f"({', '.join(both_differ) or 'none'}; same winner: "
        f"{', '.join(d for d in both if d not in differ) or 'none'}).",
    ]
    text = "\n".join(summary) + "\n"
    (OUT / "best_classifier_table.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
