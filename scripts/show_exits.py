#!/usr/bin/env python3
"""Where does a policy stop? Counts per stage, and example tasks that stop in the MIDDLE of the workflow. CPU only.

  python scripts/show_exits.py --traces results/2026*_c7_math_test_s1
  python scripts/show_exits.py --traces results/2026*_c7_math_test_s1 --threshold 0.0787     # cautious controller
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
import transfer_eval as te  # noqa: E402
from adapt_eval import controller  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.scorer import load_scorer  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.skip.vetoes import VETOES  # noqa: E402


def short(dp: Dict[str, Any]) -> str:
    """A number or letter is shown as it is; code is shown as 'test passed' / 'test failed'."""
    f = dp["features"]
    if f.get("has_check", 0.0) >= 1.0:
        return "test passed" if f.get("check_all_pass", 0.0) >= 1.0 else "test failed"
    return str(dp["answer"] or "-")[:14]


def main() -> None:
    ap = argparse.ArgumentParser(description="Show where each policy stops, with examples of mid-workflow stops.")
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--scorer", type=Path, default=Path("artifacts/skip/frozen.json"))
    ap.add_argument("--threshold", type=float, default=None, help="Use this threshold instead of the saved one.")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()

    recs = load_records(args.traces)
    scorer = load_scorer(args.scorer)
    tau = scorer.meta.get("threshold") if args.threshold is None else args.threshold
    vetoes = scorer.meta.get("vetoes", list(VETOES))
    policies = {"simple rule": simple_rule,
                f"controller (threshold {tau:.4g})": controller(scorer, tau, vetoes),
                f"simple rule + controller (threshold {tau:.4g})": te.hybrid(scorer, tau, vetoes)}
    print(f"{recs[0]['domain']}: {len(recs)} tasks | stages in order: {' -> '.join(DP_NAMES)} -> end of the full workflow")
    for name, choose in policies.items():
        outs = [(rec, replay.run_policy(rec, choose, DP_NAMES)) for rec in recs]
        where = collections.Counter((f"{o['dp']} ({o['action']})" if o["early"] else "end of the full workflow") for _, o in outs)
        print(f"\n== {name}")
        for key in [f"{d} ({a})" for d in DP_NAMES for a in ("exit", "repair", "vote")] + ["end of the full workflow"]:
            if where.get(key):
                print(f"   stops at {key:<34}{where[key]:>5} tasks")
        middle = [(rec, o) for rec, o in outs if o["early"] and o["dp"] != "first"]
        print(f"   stops in the middle (after the first agent, before the end): {len(middle)} tasks. Examples:")
        for rec, o in middle[: args.examples]:
            path = " -> ".join(f"{dp['name']}={short(dp)}" for dp in rec["dps"])
            cost = o["cost"]
            print(f"     task {rec['task_id']}: stopped at {o['dp']} after {cost['calls']:.0f} calls, {cost['in_tok'] + cost['out_tok']:.0f} tokens"
                  f" | {'RIGHT' if o['correct'] else 'wrong'} | full workflow would be {'right' if rec['full']['correct'] else 'wrong'}")
            print(f"        answers by stage: {path}")
        if not middle:
            print("     (none: this policy either stops at the first agent or runs to the end)")


if __name__ == "__main__":
    main()
