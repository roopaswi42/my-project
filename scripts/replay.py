#!/usr/bin/env python3
"""Replay stopping policies on saved full-workflow traces. No model calls; runs on the CPU in seconds.

  python scripts/replay.py --traces results/<collect_test_run> --scorer artifacts/skip/scorer.json

Every policy is scored the same way: accuracy on gold labels, agreement with the full workflow, and cost.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import choose_action, simple_rule  # noqa: E402
from las_mbpp.skip.scorer import load_scorer  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.skip.vetoes import VETOES, fired  # noqa: E402

COST_KEYS = ["calls", "in_tok", "out_tok", "llm_sec"]
Choose = Callable[[Dict[str, Any]], str]


def run_policy(rec: Dict[str, Any], choose: Choose, allowed: List[str]) -> Dict[str, Any]:
    """Apply choose(dp) -> continue | exit | repair | vote at each allowed decision point of one saved task."""
    carry = {k: 0.0 for k in COST_KEYS}  # cost of a vote that was asked for; paid whatever happens next

    def plus(cost: Dict[str, float], extra: Dict[str, float]) -> Dict[str, float]:
        return {k: cost[k] + extra[k] for k in COST_KEYS}

    for dp in rec["dps"]:
        if dp["name"] not in allowed:
            continue
        action = choose(dp)
        if action == "repair" and "repair" not in dp:
            action = "continue"  # that branch was not collected at this decision point
        if action == "vote":
            vote = dp.get("vote")
            if vote is None:
                continue  # the vote branch was not collected here
            carry = plus(carry, vote["extra"])
            if not vote["all_yes"]:
                continue
            return {"early": True, "action": "vote", "dp": dp["name"], "correct": dp["correct"],
                    "same": dp["same_as_final"], "cost": plus(dp["cum"], carry)}
        if action == "exit":
            return {"early": True, "action": "exit", "dp": dp["name"], "correct": dp["correct"],
                    "same": dp["same_as_final"], "cost": plus(dp["cum"], carry)}
        if action == "repair":
            rep = dp["repair"]
            return {"early": True, "action": "repair", "dp": dp["name"], "correct": rep["correct"],
                    "same": rep["same_as_final"], "cost": plus(plus(dp["cum"], rep["extra"]), carry)}
    full = rec["full"]
    return {"early": False, "action": "full", "dp": "", "correct": full["correct"], "same": True, "cost": plus(full["cum"], carry)}


def evaluate(records: List[Dict[str, Any]], choose: Choose, allowed: List[str]) -> Dict[str, float]:
    outs = [run_policy(rec, choose, allowed) for rec in records]
    n = len(records)
    full_acc = sum(bool(r["full"]["correct"]) for r in records) / n
    full_tok = sum(r["full"]["cum"]["in_tok"] + r["full"]["cum"]["out_tok"] for r in records) / n
    full_sec = sum(r["full"]["cum"]["llm_sec"] for r in records) / n
    early = [o for o in outs if o["early"]]
    tok = sum(o["cost"]["in_tok"] + o["cost"]["out_tok"] for o in outs) / n
    sec = sum(o["cost"]["llm_sec"] for o in outs) / n
    changed = sum(1 for o in early if not o["same"])
    # the "same answer" check said same, but gold correctness differs: the check missed a real difference
    missed = sum(1 for o, r in zip(outs, records) if o["early"] and o["same"] and bool(o["correct"]) != bool(r["full"]["correct"]))
    return {
        "accuracy": 100 * sum(bool(o["correct"]) for o in outs) / n,
        "vs_full": 100 * (sum(bool(o["correct"]) for o in outs) / n - full_acc),
        "exit_rate": 100 * len(early) / n,
        "changed_in_exits": 100 * changed / len(early) if early else 0.0,
        "check_missed": 100 * missed / len(early) if early else 0.0,
        "tokens": tok,
        "tokens_saved": 100 * (1 - tok / full_tok) if full_tok else 0.0,
        "llm_sec": sec,
        "time_saved": 100 * (1 - sec / full_sec) if full_sec else 0.0,
        "calls": sum(o["cost"]["calls"] for o in outs) / n,
    }


def rule_without_vote(dp: Dict[str, Any]) -> str:
    """The simple rule, but tasks that would be voted on run the full workflow instead."""
    action = simple_rule(dp)
    return "continue" if action == "vote" else action


def simple_policies() -> Dict[str, Choose]:
    return {
        "full workflow": lambda dp: "continue",
        "always exit after first agent": lambda dp: "exit" if dp["name"] == "first" else "continue",
        "first agent, then check+repair": lambda dp: "repair" if dp["name"] == "first" else "continue",
        "first agent; repair only if check fails": lambda dp: (
            "continue" if dp["name"] != "first" else
            ("exit" if dp["features"].get("check_all_pass", 0.0) >= 1.0 or dp["features"].get("has_check", 0.0) < 1.0 else "repair")),
        "exit when a check passes": lambda dp: "exit" if dp["features"].get("check_all_pass", 0.0) >= 1.0 else "continue",
        "exit when all agents agree": lambda dp: "exit" if dp["features"].get("unanimous", 0.0) >= 1.0 else "continue",
        "simple rule (check, else vote, else agree)": simple_rule,
        "simple rule without the vote": rule_without_vote,
    }


def scorer_policy(scorer: Any, tau: float, vetoes: List[str], allow_repair: bool) -> Choose:
    def choose(dp: Dict[str, Any]) -> str:
        return choose_action(dp, scorer.predict(dp["features"]), tau, vetoes=vetoes, allow_repair=allow_repair, allowed=DP_NAMES)

    return choose


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay stopping policies on saved traces.")
    ap.add_argument("--traces", nargs="+", required=True, help="Collect run folders (usually the test split).")
    ap.add_argument("--scorer", type=Path, default=None, help="Trained scorer (.json or .pkl). Omit to see only the simple rules.")
    ap.add_argument("--vetoes", default=",".join(VETOES), help=f"Hard rules to apply, from {list(VETOES)}, or 'none'.")
    ap.add_argument("--actions", choices=["exit", "exit+repair"], default="exit+repair",
                    help="exit+repair: when a hard rule fires and a repair branch exists, take it.")
    ap.add_argument("--decision_points", default="all", help=f"Where stopping is allowed: 'all' or comma-separated from {DP_NAMES}.")
    ap.add_argument("--taus", default="", help="Comma-separated thresholds (default: the scorer's own grid).")
    ap.add_argument("--out_csv", type=Path, default=None)
    args = ap.parse_args()

    records = load_records(args.traces)
    allowed = DP_NAMES if args.decision_points == "all" else [s.strip() for s in args.decision_points.split(",")]
    vetoes = [] if args.vetoes == "none" else [s.strip() for s in args.vetoes.split(",") if s.strip()]

    policies: Dict[str, Choose] = dict(simple_policies())
    if args.scorer:
        scorer = load_scorer(args.scorer)
        taus = [float(t) for t in args.taus.split(",")] if args.taus else scorer.threshold_grid
        for tau in taus:
            policies[f"controller tau={tau:.3f}"] = scorer_policy(scorer, tau, vetoes, args.actions == "exit+repair")

    rows = []
    for domain in sorted({r["domain"] for r in records}):
        part = [r for r in records if r["domain"] == domain]
        has_check = any(dp["features"].get("has_check", 0.0) > 0 for r in part for dp in r["dps"])
        for name, choose in policies.items():
            if not has_check and "check" in name:
                continue  # these rules need a runnable check, which this domain does not have
            rows.append({"domain": domain, "n": len(part), "policy": name, **evaluate(part, choose, allowed)})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(f"Hard rules: {vetoes or 'none'} | actions: {args.actions} | stopping allowed at: {allowed}")
    print("accuracy, vs_full, exit_rate, changed_in_exits, check_missed, tokens_saved, time_saved are in %.\n")
    for domain, part in table.groupby("domain"):
        print(f"== {domain}  ({int(part['n'].iloc[0])} tasks)")
        print(part.drop(columns=["domain", "n"]).round(2).to_string(index=False))
        print()
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out_csv, index=False)
        print(f"Saved table to {args.out_csv}")


if __name__ == "__main__":
    main()