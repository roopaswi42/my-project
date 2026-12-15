#!/usr/bin/env python3
"""Leave-one-domain-out test with NO peeking at the held-out domain. CPU only.

For each held-out domain:
  1. train the stop controller on the training traces of the OTHER domains only
  2. choose its threshold on those same source traces (never on the held-out domain)
  3. apply controller + threshold to the held-out TEST traces
  4. compare with the full workflow and with fixed rules, using paired tests on the same tasks

  python scripts/transfer_eval.py --train results/<code_train> results/<math_train> results/<physics_train> \
                                  --test  results/<code_test>  results/<math_test>  results/<physics_test>
"""
from __future__ import annotations

import argparse
import math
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
from las_mbpp.skip.policy import choose_action  # noqa: E402
from las_mbpp.skip.scorer import ChangeScorer  # noqa: E402
from las_mbpp.skip.traces import load_records, to_frame  # noqa: E402
from las_mbpp.skip.vetoes import VETOES  # noqa: E402

Choose = Callable[[Dict[str, Any]], str]


def mcnemar(a: List[bool], b: List[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n)


def hand_rule(dp: Dict[str, Any]) -> str:
    """The best fixed rule we know: with a runnable check, repair on failure; without one, stop when agents agree."""
    f = dp["features"]
    if f.get("has_check", 0.0) >= 1.0:
        if dp["name"] != "first":
            return "continue"
        return "exit" if f.get("check_all_pass", 0.0) >= 1.0 else "repair"
    return "exit" if f.get("unanimous", 0.0) >= 1.0 else "continue"


def controller(scorer: ChangeScorer, tau: Optional[float], vetoes: List[str]) -> Choose:
    return lambda dp: choose_action(dp, scorer.predict(dp["features"]), tau, vetoes=vetoes, allow_repair=True, allowed=DP_NAMES)


def main() -> None:
    ap = argparse.ArgumentParser(description="Leave-one-domain-out evaluation without peeking.")
    ap.add_argument("--train", nargs="+", required=True, help="Training-split collect runs, all domains.")
    ap.add_argument("--test", nargs="+", required=True, help="Test-split collect runs, all domains.")
    ap.add_argument("--select", choices=["change", "accuracy"], default="change",
                    help="How the threshold is chosen on the SOURCE domains. change: largest threshold whose early stops "
                         "differ from the full workflow at most --alpha of the time (needs no gold labels). "
                         "accuracy: cheapest threshold whose source accuracy is at least the full workflow's (uses gold labels of the source domains).")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--feature_groups", default=",".join(GROUPS))
    ap.add_argument("--vetoes", default=",".join(VETOES))
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--grid_size", type=int, default=40)
    args = ap.parse_args()

    names = feature_names([g.strip() for g in args.feature_groups.split(",") if g.strip()])
    cols = [f"f_{n}" for n in names]
    vetoes = [] if args.vetoes == "none" else [s.strip() for s in args.vetoes.split(",") if s.strip()]
    train_recs, test_recs = load_records(args.train), load_records(args.test)
    frame = to_frame(train_recs, "change")
    print(f"Threshold chosen on source domains by: {args.select}" + (f" (alpha = {args.alpha})" if args.select == "change" else ""))
    print("p-values are exact McNemar tests on the same tasks, against the full workflow.\n")

    for held in sorted({r["domain"] for r in test_recs}):
        src = frame[frame["domain"] != held]
        src_recs = [r for r in train_recs if r["domain"] != held]
        target = [r for r in test_recs if r["domain"] == held]
        if src.empty or len(np.unique(src["y"])) < 2:
            print(f"== held out: {held}: skipped (no usable source traces)\n")
            continue
        x, y = src[cols].to_numpy(dtype=float), src["y"].to_numpy(dtype=int)
        params = fit(x, y, domain_weights(src["domain"]), "logistic", args.C)
        grid = sorted(set(np.round(np.quantile(predict(params, x), np.linspace(0.02, 0.98, args.grid_size)), 6).tolist()))
        scorer = ChangeScorer(feature_names=names, mean=params["mean"], std=params["std"], coef=params["coef"],
                              intercept=params["intercept"], threshold_grid=grid)

        # choose the threshold on the source domains only; every source domain must satisfy the rule
        src_domains = sorted(src["domain"].unique())
        chosen: Optional[float] = None
        for tau in grid:
            ok = True
            for dom in src_domains:
                part = [r for r in src_recs if r["domain"] == dom]
                m = replay.evaluate(part, controller(scorer, tau, vetoes), DP_NAMES)
                ok = ok and (m["changed_in_exits"] <= 100 * args.alpha if args.select == "change" else m["vs_full"] >= 0.0)
            if ok:
                chosen = tau  # thresholds are increasing, so the last one that passes is the cheapest

        policies: Dict[str, Choose] = {
            "full workflow": lambda dp: "continue",
            "always exit after first agent": lambda dp: "exit" if dp["name"] == "first" else "continue",
            "exit when all agents agree": lambda dp: "exit" if dp["features"].get("unanimous", 0.0) >= 1.0 else "continue",
            "best fixed rule (check, else agree)": hand_rule,
            "controller (never saw this domain)": controller(scorer, chosen, vetoes),
        }
        full_correct = [bool(r["full"]["correct"]) for r in target]
        print(f"== held out: {held}  ({len(target)} test tasks) | trained on {src_domains} | threshold = {chosen}")
        print(f"   {'policy':<38}{'accuracy':>9}{'vs full':>9}{'p':>7}{'tokens':>9}{'saved':>8}{'calls':>7}{'differs':>9}")
        for name, choose in policies.items():
            outs = [replay.run_policy(r, choose, DP_NAMES) for r in target]
            m = replay.evaluate(target, choose, DP_NAMES)
            p = mcnemar([bool(o["correct"]) for o in outs], full_correct)
            differs = 100 * sum(1 for o in outs if o["early"] and not o["same"]) / len(outs)
            print(f"   {name:<38}{m['accuracy']:>8.2f}%{m['vs_full']:>+9.2f}{p:>7.2f}{m['tokens']:>9.0f}{m['tokens_saved']:>7.1f}%{m['calls']:>7.2f}{differs:>8.1f}%")
        print()
    print("'differs' = share of ALL tasks whose returned answer is not the full workflow's answer.")
    print("If threshold = None, no threshold met the rule on the source domains, so the controller runs the full workflow.")


if __name__ == "__main__":
    main()