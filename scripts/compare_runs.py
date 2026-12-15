#!/usr/bin/env python3
"""Compare two methods over several seeds: mean and spread, plus paired tests on the same tasks.

  python scripts/compare_runs.py --a results/*_fixed_hidden_s? --b results/*_las_hidden_s? --name_a fixed --name_b LAS

Works on any run folder that has a summary.csv (baselines, collect runs and deploy runs).
Runs are paired in the order given (first of --a with first of --b, and so on), so list the seeds in the same order.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd

METRICS = [("accuracy %", "final_is_correct", 100.0), ("total tokens", "total_tokens", 1.0),
           ("output tokens", "output_tokens", 1.0), ("LLM calls", "llm_calls", 1.0), ("wall-clock s", "wall_sec", 1.0)]


def load(run_dir: str) -> pd.DataFrame:
    df = pd.read_csv(Path(run_dir) / "summary.csv")
    df["final_is_correct"] = df["final_is_correct"].astype(str).str.strip().str.lower().isin({"true", "1"}).astype(float)
    return df.drop_duplicates("task_id").set_index("task_id")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact test on the tasks where exactly one method is right."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_ci(diffs: List[float], n_boot: int = 5000, seed: int = 0) -> List[float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare two groups of runs.")
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--name_a", default="A")
    ap.add_argument("--name_b", default="B")
    args = ap.parse_args()

    groups: Dict[str, List[pd.DataFrame]] = {args.name_a: [load(d) for d in args.a], args.name_b: [load(d) for d in args.b]}
    print(f"{'metric':<16}" + "".join(f"{name + ' (mean ± sd over runs)':>36}" for name in groups))
    for label, col, scale in METRICS:
        cells = []
        for runs in groups.values():
            vals = [scale * r[col].mean() for r in runs if col in r.columns]
            if not vals:
                cells.append("not recorded")
                continue
            sd = (sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
            cells.append(f"{sum(vals) / len(vals):.2f} ± {sd:.2f}  (n={len(vals)})")
        print(f"{label:<16}" + "".join(f"{c:>36}" for c in cells))

    pairs = list(zip(groups[args.name_a], groups[args.name_b]))
    if not pairs:
        return
    acc_diffs: List[float] = []
    tok_a = tok_b = 0.0
    only_a = only_b = 0
    for ra, rb in pairs:
        common = ra.index.intersection(rb.index)
        da, db = ra.loc[common], rb.loc[common]
        acc_diffs += (db["final_is_correct"] - da["final_is_correct"]).tolist()
        only_a += int(((da["final_is_correct"] == 1) & (db["final_is_correct"] == 0)).sum())
        only_b += int(((da["final_is_correct"] == 0) & (db["final_is_correct"] == 1)).sum())
        tok_a += float(da["total_tokens"].sum())
        tok_b += float(db["total_tokens"].sum())
    lo, hi = bootstrap_ci(acc_diffs)
    print(f"\nPaired on the same tasks ({len(pairs)} run pairs, {len(acc_diffs)} task comparisons):")
    print(f"  accuracy, {args.name_b} minus {args.name_a}: {100 * sum(acc_diffs) / len(acc_diffs):+.2f} points  (95% interval {100 * lo:+.2f} to {100 * hi:+.2f})")
    print(f"  tasks only {args.name_a} got right: {only_a} | only {args.name_b}: {only_b} | exact McNemar p = {mcnemar_exact(only_a, only_b):.3f}")
    if tok_a > 0:
        print(f"  total tokens, {args.name_b} relative to {args.name_a}: {100 * (tok_b / tok_a - 1):+.1f}%")
    print("  An interval that includes 0, or p above 0.05, means the accuracy difference is not established.")


if __name__ == "__main__":
    main()