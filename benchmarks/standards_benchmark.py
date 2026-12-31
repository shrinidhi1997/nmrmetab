"""Identification benchmark on standard mixtures of known composition.

Usage:  python benchmarks/standards_benchmark.py [DATA_ROOT] [--scope all|ecoli]

For each standard it reports the rank of every true compound in the consensus
table, recall in the top-k and how many false compounds score above the
"high confidence" threshold. Used to tune identification defaults.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

import nmrmetab as nm
from nmrmetab.core.pipeline import ProcessingConfig, process_spectrum
from nmrmetab.identify import identify
from nmrmetab.library import Library, load_default_library

warnings.filterwarnings("ignore")

REFS = {"ACCTPY-20": "glucose"}

STANDARDS = {
    "HAIRD-120": (r"standards\HAIRD aminoacids\HAIRD-120-1H\HAIRD-120-1H\1",
                  ["L-Histidine", "L-Alanine", "L-Isoleucine", "L-Arginine", "L-Aspartic acid"]),
    "HAIRD-30": (r"standards\HAIRD aminoacids\HAIRD-120-1H\HAIRD-30-1H\1",
                 ["L-Histidine", "L-Alanine", "L-Isoleucine", "L-Arginine", "L-Aspartic acid"]),
    "SWEPF-120": (r"standards\SWEPF\SWEPF-60-1H\SWEPF-120-1H\1",
                  ["L-Serine", "L-Tryptophan", "L-Glutamic acid", "L-Proline", "L-Phenylalanine"]),
    "MOLPG-40": (r"standards\24-2-26 MOLPG\MOLPG-40-1H\4",
                 ["L-Methionine", "L-Leucine", "L-Proline", "Glycine", "L-Ornithine"]),
    "ACCTPY-20": (r"standards\glucose trehalose sodium, acetate pyruate\ACCTPY-DXTH-20-1H\ACCTPY-DXTH-20-1H\1",
                  ["Acetic acid", "Pyruvic acid", "D-Glucose", "D-Trehalose"]),
}


def canon(lib, name):
    hits = lib.search(name)
    return hits[0].group_key if hits else name.lower()


def main(argv=None):
    ap = argparse.ArgumentParser()
    default_root = os.environ.get("NMRMETAB_TEST_DATA")
    local = Path(__file__).resolve().parents[1] / "tests" / "local_data_root.txt"
    if not default_root and local.exists():
        lines = local.read_text(encoding="utf8").strip().splitlines()
        default_root = lines[0].strip() if lines else None
    ap.add_argument("root", nargs="?", default=default_root,
                    help="folder holding the standards (default: $NMRMETAB_TEST_DATA or tests/local_data_root.txt)")
    ap.add_argument("--scope", default="all", choices=["all", "ecoli"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--extra", nargs="*", default=[], help="additional library files (.json.gz) to test")
    ap.add_argument("--high", type=float, default=0.8)
    ap.add_argument("--cache", action="store_true", help="store raw tables for fusion_eval.py")
    args = ap.parse_args(argv)
    if not args.root:
        ap.error("give the folder with the standards, or set NMRMETAB_TEST_DATA")
    lib = load_default_library()
    for f in args.extra:
        lib = lib.merge(Library.load(f))
    keylib = {c.id: c for c in lib}
    rows = []
    for name, (rel, truth) in STANDARDS.items():
        if args.only and name not in args.only:
            continue
        path = Path(args.root) / rel
        if not path.exists():
            print(f"skip {name}: {path} missing")
            continue
        t0 = time.time()
        s = process_spectrum(nm.read(path), ProcessingConfig(reference_compound=REFS.get(name, "DSS")))
        res = identify(s, lib, ecoli_only=args.scope == "ecoli",
                       reference={"ppm": 0, "nH": 9, "conc_mM": 1.0})
        if args.cache:
            import pickle
            cdir = Path(__file__).parent / "cache"
            cdir.mkdir(exist_ok=True)
            (cdir / f"{name}.pkl").write_bytes(pickle.dumps({k: res[k] for k in ("match", "profile", "shape")}))
        cons = res["consensus"].reset_index(drop=True)
        keys = [keylib[c].group_key if c in keylib else str(n).lower()
                for c, n in zip(cons.get("compound_id", [""] * len(cons)), cons["compound"])]
        truth_keys = {canon(lib, t): t for t in truth}
        ranks = {}
        for k, t in truth_keys.items():
            ranks[t] = keys.index(k) + 1 if k in keys else None
        high = cons[cons["confidence"] >= args.high]
        hk = [keys[i] for i in high.index]
        fp = [cons.loc[i, "compound"] for i in high.index if keys[i] not in truth_keys
              and cons.loc[i, "compound"] not in ("DSS", "TSP", "DSS-d6")]
        tp = sum(1 for k in hk if k in truth_keys)
        recall5 = sum(1 for r in ranks.values() if r and r <= len(truth) + 2) / len(truth)
        rows.append({"standard": name, "recall@n+2": recall5, "TP_high": tp, "FP_high": len(fp),
                     "precision_high": tp / max(len(hk), 1), "seconds": round(time.time() - t0, 1),
                     **{f"rank:{t}": r for t, r in ranks.items()}})
        print(f"\n== {name} ({time.time() - t0:.0f}s)  ranks: {ranks}")
        print(f"   high-confidence false positives: {fp[:12]}")
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["standard", "recall@n+2", "TP_high", "FP_high", "precision_high", "seconds"]])
        if len(df):
            print(f"\nmean recall@n+2 = {df['recall@n+2'].mean():.3f}; "
                  f"mean precision(conf>={args.high}) = {df['precision_high'].mean():.3f}")
    return df


if __name__ == "__main__":
    main(sys.argv[1:])
