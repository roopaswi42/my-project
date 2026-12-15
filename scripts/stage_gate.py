#!/usr/bin/env python3
"""A gate at EVERY stage that compares the new answer with the answers saved from earlier stages. CPU only.

With a test (code): stop at the first stage whose answer passes the visible test.
Without a test (math): at a debate round, stop when the agents agree; at the later single-agent stages
(consensus, reflection, verification), stop when the new answer agrees with saved earlier answers.

  python scripts/stage_gate.py --traces results/2026*_c7_math_test_s1 results/2026*_c7_mathhard_test_s1
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path
from typing import Any, Callable, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
from ladder import mcnemar, rule_majority  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402

DEBATE = ("debate_initial", "debate_final")


def gate(later: Callable[[Dict[str, float]], bool], two_agree: bool = False) -> Callable[[Dict[str, Any]], str]:
    """later(features) -> True if a single-agent stage's answer agrees enough with the saved earlier answers."""
    def choose(dp: Dict[str, Any]) -> str:
        f = dp["features"]
        if f.get("has_check", 0.0) >= 1.0:   # code: the test is checked at every stage
            return "exit" if f.get("check_all_pass", 0.0) >= 1.0 else "continue"
        if dp["name"] == "first":
            return "vote" if dp.get("can_vote") else "continue"
        if dp["name"] in DEBATE:
            agree = f.get("agree_frac", 0.0) >= 0.66 if two_agree else f.get("unanimous", 0.0) >= 1.0
            return "exit" if agree else "continue"
        return "exit" if later(f) else "continue"
    return choose


POLICIES: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "full workflow": lambda dp: "continue",
    "simple rule (gate only where three agents answer)": simple_rule,
    "majority after round 1 (stop there)": rule_majority,
    "gate every stage: same as the previous stage": gate(lambda f: f.get("same_as_prev", 0.0) >= 1.0),
    "gate every stage: same as the two previous stages": gate(lambda f: f.get("stable_streak", 0.0) >= 0.39),
    "gate every stage: same as the saved FIRST answer": gate(lambda f: f.get("same_as_first", 0.0) >= 1.0),
    "gate every stage: two of three agree, or same as prev.": gate(lambda f: f.get("same_as_prev", 0.0) >= 1.0, two_agree=True),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Gates at every stage that compare with saved earlier answers.")
    ap.add_argument("--traces", nargs="+", required=True)
    args = ap.parse_args()
    recs = load_records(args.traces)
    print("p full / p rule = exact McNemar test against the full workflow / the simple rule, on the same tasks.\n")
    for dom in sorted({r["domain"] for r in recs}):
        part = [r for r in recs if r["domain"] == dom]
        n = len(part)
        outs = {name: [replay.run_policy(r, choose, DP_NAMES) for r in part] for name, choose in POLICIES.items()}
        ok = {name: [bool(o["correct"]) for o in v] for name, v in outs.items()}
        full, rule = ok["full workflow"], ok["simple rule (gate only where three agents answer)"]
        print(f"== {dom}  ({n} tasks)")
        print(f"   {'policy':<56}{'accuracy':>9}{'vs full':>9}{'p full':>8}{'vs rule':>9}{'p rule':>8}{'tokens':>8}{'calls':>7}")
        for name, v in outs.items():
            tok = sum(o["cost"]["in_tok"] + o["cost"]["out_tok"] for o in v) / n
            print(f"   {name:<56}{100 * sum(ok[name]) / n:>8.2f}%{100 * (sum(ok[name]) - sum(full)) / n:>+9.2f}{mcnemar(ok[name], full):>8.2f}"
                  f"{100 * (sum(ok[name]) - sum(rule)) / n:>+9.2f}{mcnemar(ok[name], rule):>8.2f}{tok:>8.0f}{sum(o['cost']['calls'] for o in v) / n:>7.2f}")
        for name in list(POLICIES)[3:]:
            where = collections.Counter(o["dp"] if o["early"] else "end" for o in outs[name])
            print(f"   stops, {name.split(': ')[1]}: " + ", ".join(f"{k} {where[k]}" for k in DP_NAMES + ["end"] if where.get(k)))
        print()


if __name__ == "__main__":
    main()
