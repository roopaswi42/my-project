#!/usr/bin/env python3
"""Where does accuracy come from? Per-stage accuracy and first-agent vs final answer.

  python scripts/stage_breakdown.py results/<run_id> [more run dirs ...]
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ORDER = ["debate_initial", "debate_final", "consensus", "reflection",
         "verification", "testing", "error_correction", "final_output_unit"]


def ok(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1"})


def breakdown(run_dir: Path) -> None:
    files = sorted(glob.glob(str(run_dir / "*" / "task_*.csv")))
    rows = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    graded_col = "full_is_correct" if "full_is_correct" in rows.columns else "is_correct"
    rows["ok"] = ok(rows[graded_col])
    rows = rows.sort_values(["task_id", "stage_index"])
    n_tasks = rows["task_id"].nunique()
    print(f"== {run_dir.name}  ({n_tasks} tasks)")

    print("  stage              tasks  outputs  mean accuracy of outputs")
    for stage in ORDER:
        part = rows[rows["stage_name"] == stage]
        if part.empty:
            continue
        print(f"  {stage:<18} {part['task_id'].nunique():>5}  {len(part):>7}  {100 * part['ok'].mean():6.2f}%")

    first = rows[rows["stage_name"] == "debate_initial"].groupby("task_id")["ok"].first()
    any_first = rows[rows["stage_name"] == "debate_initial"].groupby("task_id")["ok"].any()
    final = rows.groupby("task_id")["ok"].last()
    before_tests = rows[~rows["stage_name"].isin(["testing", "error_correction", "final_output_unit"])]
    pre = before_tests.groupby("task_id")["ok"].last()
    first, any_first, pre = (s.reindex(final.index).fillna(False).astype(bool) for s in (first, any_first, pre))

    def line(label: str, a: pd.Series, b: pd.Series) -> None:
        helped, hurt = int((~a & b).sum()), int((a & ~b).sum())
        print(f"  {label}: {100 * a.mean():.2f}% -> {100 * b.mean():.2f}%   "
              f"fixed {helped} tasks, broke {hurt} tasks, net {helped - hurt:+d}")

    print(f"  first agent alone:                {100 * first.mean():.2f}%")
    print(f"  at least one first-round agent:   {100 * any_first.mean():.2f}%")
    line("  first agent -> last stage before tests", first, pre)
    line("  last stage before tests -> final      ", pre, final)
    line("  first agent -> final                  ", first, final)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        breakdown(Path(arg))