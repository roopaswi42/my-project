#!/usr/bin/env python3
"""The evidence ladder: a few training-free stopping policies of rising cost, on saved test traces (CPU, seconds).

  python scripts/ladder.py --traces results/<code_test> results/<math_test> results/<humaneval_test>
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402

Choose = Callable[[Dict[str, Any]], str]


def mcnemar(a: List[bool], b: List[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n)


def has_check(dp: Dict[str, Any]) -> bool:
    return dp["features"].get("has_check", 0.0) >= 1.0


def rule_majority(dp: Dict[str, Any]) -> str:
    """The simple rule, but when the three first answers disagree, return the majority answer instead of going on."""
    action = simple_rule(dp)
    if action == "continue" and not has_check(dp) and not dp.get("can_vote") and dp["name"] == "debate_initial":
        return "exit"
    return action


def escalate(dp: Dict[str, Any]) -> str:
    """With a test: stop at the first stage whose answer passes it, otherwise keep going. Without a test: as rule_majority."""
    if has_check(dp):
        return "exit" if dp["features"].get("check_all_pass", 0.0) >= 1.0 else "continue"
    return rule_majority(dp)


def escalate_after_repair(dp: Dict[str, Any]) -> str:
    """With a test: stop if it passes; if it fails after the first agent, go straight to the rest of the workflow."""
    if has_check(dp):
        if dp["name"] == "first":
            return "exit" if dp["features"].get("check_all_pass", 0.0) >= 1.0 else "continue"
        return "continue"
    return rule_majority(dp)


LEVELS: Dict[str, Choose] = {
    "L0  first agent only": lambda dp: "exit" if dp["name"] == "first" else "continue",
    "L1  simple rule": simple_rule,
    "L1m simple rule, majority when agents disagree": rule_majority,
    "L2  test failed -> full workflow": escalate_after_repair,
    "L3  keep going until an answer passes the test": escalate,
    "L4  full workflow": lambda dp: "continue",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Accuracy and cost of the evidence ladder on saved test traces.")
    ap.add_argument("--traces", nargs="+", required=True)
    args = ap.parse_args()
    records = load_records(args.traces)
    print("p full = exact McNemar test against the full workflow; p rule = against the simple rule. Same tasks.\n")
    for domain in sorted({r["domain"] for r in records}):
        recs = [r for r in records if r["domain"] == domain]
        full_ok = [bool(r["full"]["correct"]) for r in recs]
        rule_ok = [bool(replay.run_policy(r, simple_rule, DP_NAMES)["correct"]) for r in recs]
        print(f"== {domain}  ({len(recs)} test tasks)")
        print(f"   {'level':<50}{'accuracy':>9}{'vs full':>9}{'p full':>8}{'vs rule':>9}{'p rule':>8}{'tokens':>8}{'saved':>8}{'calls':>7}{'sec':>7}")
        for name, choose in LEVELS.items():
            outs = [replay.run_policy(r, choose, DP_NAMES) for r in recs]
            ok = [bool(o["correct"]) for o in outs]
            m = replay.evaluate(recs, choose, DP_NAMES)
            acc_rule = 100.0 * sum(rule_ok) / len(recs)
            print(f"   {name:<50}{m['accuracy']:>8.2f}%{m['vs_full']:>+9.2f}{mcnemar(ok, full_ok):>8.2f}{m['accuracy'] - acc_rule:>+9.2f}"
                  f"{mcnemar(ok, rule_ok):>8.2f}{m['tokens']:>8.0f}{m['tokens_saved']:>7.1f}%{m['calls']:>7.2f}{m['llm_sec']:>7.1f}")
        print()
    print("L1m and L2/L3 differ from L1 only where the rule has no clear evidence: disagreeing agents (L1m) or a failed test (L2, L3).")


if __name__ == "__main__":
    main()
