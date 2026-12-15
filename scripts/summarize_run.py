#!/usr/bin/env python3
"""Summarise results/<run_id> directories of the LAS or fixed workflow.

  python scripts/summarize_run.py results/<run_id> [results/<other_run_id> ...]

Works on old runs too: everything is recomputed from the per-task CSV files.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

VALID_ACTIONS = {"early_exit", "test", "refinement"}


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0)


def _flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[col].astype(str).str.strip().str.lower().isin({"true", "1"})


def _strict_action(raw: object) -> str:
    """The action if the scheduler reply is clean JSON with a valid action, else ''."""
    text = "" if raw is None or (isinstance(raw, float) and raw != raw) else str(raw)
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return ""
    try:
        action = str(json.loads(match.group(0)).get("action", "")).strip().lower()
    except (json.JSONDecodeError, AttributeError):
        return ""
    return action if action in VALID_ACTIONS else ""


def summarize(run_dir: Path) -> None:
    summary = pd.read_csv(run_dir / "summary.csv")
    files = sorted(glob.glob(str(run_dir / "*" / "task_*.csv")))
    rows = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    rows["_out"] = _num(rows, "output_tokens") + _num(rows, "las_output_tokens")
    rows["_all"] = _num(rows, "total_tokens") + _num(rows, "las_total_tokens")
    rows["_lat"] = _num(rows, "latency_sec") + _num(rows, "las_latency_sec") + _num(rows, "gate_latency_sec")
    rows["_wall"] = _num(rows, "task_wall_sec")
    per_task = rows.groupby(["split", "task_id"]).agg(
        out=("_out", "sum"), total=("_all", "sum"), lat=("_lat", "sum"), wall=("_wall", "max")
    )

    correct = _flag(summary, "final_is_correct")
    print(f"== {run_dir.name}")
    print(f"  tasks: {len(summary)} | accuracy: {100.0 * correct.mean():.2f}%")
    print(f"  mean output tokens per task (agents + scheduler): {per_task['out'].mean():.1f}")
    print(f"  mean total tokens per task (input + output):      {per_task['total'].mean():.1f}")
    print(f"  mean summed call latency per task:                {per_task['lat'].mean():.2f} s")
    if per_task["wall"].sum() > 0:
        print(f"  mean wall-clock per task:                         {per_task['wall'].mean():.2f} s")
    else:
        print("  mean wall-clock per task:                         not recorded in this run")

    api_error = rows["api_error"].fillna("").astype(str).str.strip() if "api_error" in rows.columns else pd.Series(dtype=str)
    print(f"  rows with an API error: {int((api_error != '').sum())}")

    routes = summary.get("final_route_action", pd.Series("", index=summary.index)).fillna("").replace("", "full_workflow")
    print("  accuracy by route (route: tasks, accuracy):")
    for route, idx in routes.groupby(routes).groups.items():
        print(f"    {route}: {len(idx)}, {100.0 * correct.loc[idx].mean():.1f}%")

    gated = rows[_num(rows, "gate_score").astype(float) > 0] if "gate_score" in rows.columns else rows.iloc[0:0]
    called = rows[_flag(rows, "las_called")]
    if len(gated):
        print(f"  gate: {len(gated)} stage outputs scored, pass rate {100.0 * _flag(gated, 'gate_passed').mean():.1f}%")
    if len(called):
        strict = called["las_output"].map(_strict_action) if "las_output" in called.columns else pd.Series("", index=called.index)
        used = called["las_action"].fillna("").astype(str)
        fallback = int((strict == "").sum())
        print(f"  scheduler: {len(called)} calls, actions {used.value_counts().to_dict()}")
        print(f"  scheduler replies that were NOT clean JSON (action guessed by fallback): {fallback} of {len(called)}")
        exits = called[used == "early_exit"]
        if len(exits):
            failing = int((~_flag(exits, "is_correct")).sum())
            print(f"  early exits taken on code that was failing the tests: {failing} of {len(exits)}")
    else:
        print("  scheduler: never called (this is the fixed full workflow, or the gate never passed)")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        summarize(Path(arg))


if __name__ == "__main__":
    main()