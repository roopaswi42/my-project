#!/usr/bin/env python3
"""Domain adaptation of the learned controller: how many tasks of a NEW benchmark does it need? CPU only.

The scorer is trained on the other benchmarks. Then N tasks of the new benchmark are used to adapt it, and the
rest of that benchmark is used for evaluation. Repeated over random choices of the N tasks.

  --adapt threshold : keep the scorer, choose only its threshold on the N tasks
  --adapt refit     : also retrain the scorer with the N tasks added (their labels need no correct answers)
  --labels gold     : the threshold is chosen with the correct answers of the N tasks
  --labels none     : the threshold is chosen without correct answers (early stops may differ from the full
                      workflow's answer on at most --alpha of the N tasks)

  python scripts/adapt_eval.py --train results/<code_train> results/<math_train> \
                               --test results/<code_test> results/<math_test> results/<humaneval_test>
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import replay  # noqa: E402
from las_mbpp.cli.train_scorer import domain_weights, fit, predict  # noqa: E402
from las_mbpp.skip.features import DP_NAMES, GROUPS, feature_names  # noqa: E402
from las_mbpp.skip.policy import choose_action, simple_rule  # noqa: E402
from las_mbpp.skip.scorer import ChangeScorer  # noqa: E402
from las_mbpp.skip.traces import load_records, to_frame  # noqa: E402
from las_mbpp.skip.vetoes import VETOES  # noqa: E402

Choose = Callable[[Dict[str, Any]], str]


def controller(scorer: ChangeScorer, tau: Optional[float], vetoes: List[str]) -> Choose:
    return lambda dp: choose_action(dp, scorer.predict(dp["features"]), tau, vetoes=vetoes, allow_repair=True, allowed=DP_NAMES)


def train_scorer(recs: List[Dict[str, Any]], c: float, grid_size: int) -> Optional[ChangeScorer]:
    frame = to_frame(recs, "change")
    names = feature_names(list(GROUPS))
    if frame.empty or len(np.unique(frame["y"])) < 2:
        return None
    x, y = frame[[f"f_{n}" for n in names]].to_numpy(dtype=float), frame["y"].to_numpy(dtype=int)
    params = fit(x, y, domain_weights(frame["domain"]), "logistic", c)
    grid = sorted(set(np.round(np.quantile(predict(params, x), np.linspace(0.02, 0.98, grid_size)), 6).tolist()))
    return ChangeScorer(feature_names=names, mean=params["mean"], std=params["std"], coef=params["coef"],
                        intercept=params["intercept"], threshold_grid=grid)


def pick_threshold(scorer: ChangeScorer, parts: List[List[Dict[str, Any]]], vetoes: List[str], labels: str,
                   alpha: float, tolerance: float) -> Optional[float]:
    """The cheapest threshold that is acceptable on every part (a part = the tasks of one benchmark)."""
    best: Optional[float] = None
    for cand in scorer.threshold_grid:
        ms = [replay.evaluate(part, controller(scorer, cand, vetoes), DP_NAMES) for part in parts if part]
        if ms and all((m["changed_in_exits"] <= 100 * alpha) if labels == "none" else (m["vs_full"] >= -tolerance) for m in ms):
            best = cand
    return best


def score(recs: List[Dict[str, Any]], choose: Choose) -> Dict[str, float]:
    m = replay.evaluate(recs, choose, DP_NAMES)
    return {"acc": m["accuracy"], "vs_full": m["vs_full"], "tokens": m["tokens"], "saved": m["tokens_saved"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="How much data from a new benchmark does the learned controller need?")
    ap.add_argument("--train", nargs="+", required=True, help="Training-split collect runs of the source benchmarks.")
    ap.add_argument("--test", nargs="+", required=True, help="Test-split collect runs, all benchmarks.")
    ap.add_argument("--sizes", type=int, nargs="+", default=[0, 10, 20, 50, 100], help="Numbers of adaptation tasks N (0 = no adaptation).")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--adapt", choices=["threshold", "refit"], default="threshold")
    ap.add_argument("--labels", choices=["gold", "none"], default="gold")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--tolerance", type=float, default=1.0, help="Accuracy points the controller may lose against the full workflow on the N tasks.")
    ap.add_argument("--vetoes", default=",".join(VETOES))
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--grid_size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    vetoes = [] if args.vetoes == "none" else [s.strip() for s in args.vetoes.split(",") if s.strip()]
    train_recs, test_recs = load_records(args.train), load_records(args.test)
    print(f"adapt = {args.adapt} | labels on the N tasks = {args.labels} | tolerance = {args.tolerance} points | {args.repeats} random draws per N")
    print("Every row is evaluated on the tasks of the new benchmark that were NOT used for adaptation.\n")

    for target in sorted({r["domain"] for r in test_recs}):
        src = [r for r in train_recs if r["domain"] != target]
        pool = [r for r in test_recs if r["domain"] == target]
        src_parts = [[r for r in src if r["domain"] == d] for d in sorted({r["domain"] for r in src})]
        base = train_scorer(src, args.C, args.grid_size)
        if base is None:
            print(f"== {target}: no usable source traces, skipped\n")
            continue
        print(f"== new benchmark: {target} ({len(pool)} tasks) | scorer trained on {sorted({r['domain'] for r in src})}")
        print(f"   {'N adaptation tasks':<22}{'controller':>11}{'vs full':>9}{'tokens':>8}{'saved':>8}{'stops early':>13}"
              f"{'| simple rule':>15}{'tokens':>8}{'| full':>9}{'tokens':>8}")
        rng = random.Random(args.seed)
        for n in args.sizes:
            if n >= len(pool) - 20:
                continue
            rows, usable = [], 0
            for _ in range(1 if n == 0 else args.repeats):
                order = pool[:]
                rng.shuffle(order)
                calib, rest = order[:n], order[n:]
                scorer = base
                if n and args.adapt == "refit":
                    scorer = train_scorer(src + calib, args.C, args.grid_size) or base
                parts = src_parts if n == 0 else [calib]
                tau = pick_threshold(scorer, parts, vetoes, args.labels, args.alpha, args.tolerance if n else 0.0)
                usable += tau is not None
                c, r, f = score(rest, controller(scorer, tau, vetoes)), score(rest, simple_rule), score(rest, lambda dp: "continue")
                rows.append((c, r, f))
            avg = lambda i, key: sum(x[i][key] for x in rows) / len(rows)  # noqa: E731
            label = "0 (no adaptation)" if n == 0 else str(n)
            print(f"   {label:<22}{avg(0, 'acc'):>10.2f}%{avg(0, 'vs_full'):>+9.2f}{avg(0, 'tokens'):>8.0f}{avg(0, 'saved'):>7.1f}%"
                  f"{100.0 * usable / len(rows):>12.0f}%{avg(1, 'acc'):>14.2f}%{avg(1, 'tokens'):>8.0f}{avg(2, 'acc'):>8.2f}%{avg(2, 'tokens'):>8.0f}")
        print()
    print("'stops early' = share of draws in which an acceptable threshold was found (otherwise the controller runs the full workflow).")


if __name__ == "__main__":
    main()
