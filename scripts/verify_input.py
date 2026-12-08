"""
Check a regenerated Component A dataset before the pipeline runs on it.

1. MD5 of the clean CSV against the preparing group's manifest.csv.
   Group 1 wrote its manifest on Windows, so its MD5s are of the CRLF file;
   the same scripts on Linux write LF. For md5_rule == "crlf" the file is
   hashed a second time with every LF turned into CRLF, which must match.
2. The regenerated split against the split committed in Component A's repo:
   pool and test row indices must be identical.

Writes audit/input_audit_<dataset_id>.json and exits 1 on any mismatch.

Usage:
  python scripts/verify_input.py --dataset-id higgs --clean-csv PATH \
      --committed-split PATH [--regenerated-split PATH]
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHUNK = 1 << 24


def md5_raw_and_crlf(path: Path) -> tuple[str, str, bool]:
    raw, crlf = hashlib.md5(), hashlib.md5()
    has_cr = False
    with path.open("rb") as fh:
        while block := fh.read(CHUNK):
            raw.update(block)
            has_cr = has_cr or b"\r" in block
            crlf.update(block.replace(b"\n", b"\r\n"))
    return raw.hexdigest(), crlf.hexdigest(), has_cr


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        pool, test = data["pool_idx"], data["test_idx"]
    else:
        sdf = pd.read_csv(path)
        pool = sdf.loc[sdf["split"] == "pool", "row_index"]
        test = sdf.loc[sdf["split"] == "test", "row_index"]
    return np.sort(np.asarray(pool, dtype=int)), np.sort(np.asarray(test, dtype=int))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-id", required=True)
    p.add_argument("--clean-csv", required=True)
    p.add_argument("--committed-split", required=True)
    p.add_argument("--regenerated-split", default=None)
    p.add_argument("--registry", default=str(ROOT / "datasets.csv"))
    p.add_argument("--audit-dir", default=str(ROOT / "audit"))
    args = p.parse_args()

    with open(args.registry, newline="") as fh:
        reg = {r["dataset_id"]: r for r in csv.DictReader(fh)}
    row = reg[args.dataset_id]
    manifest_md5 = row["manifest_md5"]
    rule = row["md5_rule"]

    raw, crlf, has_cr = md5_raw_and_crlf(Path(args.clean_csv))
    if not manifest_md5:
        md5_ok, compared = True, "no manifest (local dataset)"
    elif raw == manifest_md5:
        md5_ok, compared = True, "raw"
    elif rule == "crlf" and not has_cr and crlf == manifest_md5:
        md5_ok, compared = True, "LF->CRLF normalised"
    else:
        md5_ok, compared = False, "MISMATCH"

    committed_pool, committed_test = load_split(Path(args.committed_split))
    split_ok, split_note = True, "regenerated split not checked"
    if args.regenerated_split:
        regen_pool, regen_test = load_split(Path(args.regenerated_split))
        split_ok = np.array_equal(regen_pool, committed_pool) and np.array_equal(regen_test, committed_test)
        split_note = "pool_idx and test_idx identical" if split_ok else "pool_idx/test_idx DIFFER"

    audit = {
        "dataset_id": args.dataset_id,
        "source": row["source"],
        "manifest_md5": manifest_md5,
        "md5_rule": rule,
        "regenerated_md5_lf": raw,
        "regenerated_md5_crlf": crlf if rule == "crlf" else None,
        "md5_match": md5_ok,
        "md5_compared_as": compared,
        "n_pool": int(len(committed_pool)),
        "n_test": int(len(committed_test)),
        "split_match": split_ok,
        "split_note": split_note,
    }
    out = Path(args.audit_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"input_audit_{args.dataset_id}.json").write_text(json.dumps(audit, indent=2) + "\n")

    print(f"{args.dataset_id}: manifest {manifest_md5 or '-'} | regenerated {raw} | "
          f"MD5 {'OK' if md5_ok else 'MISMATCH'} ({compared}) | split: {split_note}")
    if not (md5_ok and split_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
