#!/usr/bin/env python3
"""Do the controller's signals carry over to a benchmark? CPU only.

For every benchmark it reports how well a score separates good from bad cases (AUROC: 0.5 = guessing, 1.0 = perfect):
  frozen -> changes : the frozen controller's score against what it was trained for (will the answer still change?)
  frozen -> wrong   : the same score against what we actually care about (is the answer wrong?)
  ceiling -> wrong  : the best these 25 signals can do on THIS benchmark (trained on it with the correct answers,
                      5-fold cross-validation by task). A low ceiling means the signals themselves are not enough.

  python scripts/signal_check.py --traces results/2026*_c7_math_test_s1 results/2026*_c7_mathhard_test_s1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from las_mbpp.skip.features import ALL_FEATURES, DP_NAMES  # noqa: E402
from las_mbpp.skip.scorer import load_scorer  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402


def auc(y: np.ndarray, s: np.ndarray) -> str:
    return "    -" if len(np.unique(y)) < 2 else f"{roc_auc_score(y, s):.3f}"


def ceiling(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold scores of a logistic model trained on this benchmark's own correct answers."""
    out = np.full(len(y), np.nan)
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 5:
        return out
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        if len(np.unique(y[train])) < 2:
            continue
        mean, std = x[train].mean(axis=0), x[train].std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        model = LogisticRegression(C=1.0, max_iter=5000).fit((x[train] - mean) / std, y[train])
        out[test] = model.predict_proba((x[test] - mean) / std)[:, 1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Check whether the controller's signals transfer.")
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--scorer", type=Path, default=Path("artifacts/skip/frozen.json"))
    args = ap.parse_args()
    scorer = load_scorer(args.scorer)
    recs = load_records(args.traces)
    print(f"Frozen controller: {args.scorer} | trained on {scorer.meta.get('sources')}")
    print("AUROC: 0.5 = no better than guessing, 0.7 = useful, 0.9 = strong.\n")
    for dom in sorted({r["domain"] for r in recs}):
        rows: List[Dict[str, Any]] = [{"task": r["task_key"], "dp": dp["name"], "f": dp["features"], "score": scorer.predict(dp["features"]),
                                       "changes": int(not dp["same_as_final"]), "wrong": int(not dp["correct"])}
                                      for r in recs if r["domain"] == dom for dp in r["dps"]]
        x = np.array([[float(row["f"].get(n, 0.0)) for n in ALL_FEATURES] for row in rows])
        wrong = np.array([row["wrong"] for row in rows])
        changes = np.array([row["changes"] for row in rows])
        score = np.array([row["score"] for row in rows])
        top = ceiling(x, wrong, np.array([row["task"] for row in rows]))
        names = np.array([row["dp"] for row in rows])
        print(f"== {dom}  ({len({row['task'] for row in rows})} tasks)")
        print(f"   {'decision point':<18}{'answers wrong':>14}{'answer changes later':>22}{'frozen -> changes':>19}{'frozen -> wrong':>17}{'ceiling -> wrong':>18}")
        for label, mask in [("all points", np.ones(len(rows), dtype=bool))] + [(d, names == d) for d in DP_NAMES]:
            ok = mask & ~np.isnan(top)
            print(f"   {label:<18}{100 * wrong[mask].mean():>13.1f}%{100 * changes[mask].mean():>21.1f}%"
                  f"{auc(changes[mask], score[mask]):>19}{auc(wrong[mask], score[mask]):>17}{auc(wrong[ok], top[ok]) if ok.any() else '    -':>18}")
        print()


if __name__ == "__main__":
    main()
