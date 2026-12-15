#!/usr/bin/env python3
"""The simple rule with two extra checks before exit, with no model calls. CPU only.

For code tasks in a saved run. The simple rule: after the first agent, exit if the visible test passes, else one repair call.
Here an answer that passes the visible test must also pass the extra checks before it may exit:
  second test : the task's SECOND dataset test (never shown to the model). MBPP only.
  properties  : on changed versions of the example input the answer must not crash on most of them,
                must return the same kind of value as on the example, and must give the same result when run twice.
Passes -> exit. Fails -> go on to the next stage and check again. Nothing accepted -> the best saved answer (rollback).
A first answer that fails the visible test is handled as before: one repair call, then stop.

  python scripts/extra_checks.py --traces results/2026*_c7_code_test_s1
  python scripts/extra_checks.py --traces results/plus_c7_code_test_s1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
from ladder import escalate, mcnemar  # noqa: E402
from las_mbpp.domains import get_domain  # noqa: E402
from las_mbpp.skip.equivalence import BehaviorOracle  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.workflows.mbpp_las_distilbert import evaluate_code  # noqa: E402


def kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def properties(oracle: BehaviorOracle, code: str) -> Dict[str, bool]:
    """Flags raised by the property checks. True = suspicious."""
    sig = oracle.signature(code)
    if not sig:
        return {"crash": False, "type": False, "unstable": False}
    items = [json.loads(s) for s in sig]
    seen = [kind(it[1]) for it in items[: oracle.n_visible] if it[0] == "ok"]      # kinds returned on the example input
    changed = items[oracle.n_visible:]
    crash = bool(changed) and sum(it[0] != "ok" for it in changed) > len(changed) / 2
    wrong_type = bool(seen) and any(it[0] == "ok" and kind(it[1]) not in seen for it in changed)
    again = BehaviorOracle(setup_code=oracle.setup_code, calls=oracle.calls, mode=oracle.mode, n_visible=oracle.n_visible).signature(code)
    return {"crash": crash, "type": wrong_type, "unstable": again != sig}


def tok(cost: Dict[str, float]) -> float:
    return cost["in_tok"] + cost["out_tok"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Simple rule + second dataset test + property checks, on saved code runs. No model calls.")
    ap.add_argument("--traces", nargs="+", required=True, help="One code run: MBPP, HumanEval, or their EvalPlus-graded copies.")
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args()

    records = load_records(args.traces)
    name = records[0]["domain"]
    domain = get_domain(name.replace("_plus", ""))
    if not getattr(domain, "has_check", False):
        raise SystemExit(f"'{name}' has no visible test. This script is for code runs.")
    tasks = {(s, t["task_id"]): t for s in sorted({r["split"] for r in records}) for t in domain.load_tasks(s, None, 1)}

    rows: List[Dict[str, Any]] = []
    for n, rec in enumerate(records, 1):
        task = tasks[(rec["split"], rec["task_id"])]
        extra = [t for t in task["all_tests"] if t not in task["tests"] and t.strip().startswith("assert") and "\n" not in t.strip()]
        second = extra[:1]  # the second dataset test, if the dataset has single-line tests (MBPP)
        gate = replay.run_policy(rec, escalate, DP_NAMES)
        rule = replay.run_policy(rec, simple_rule, DP_NAMES)
        row = {"task_id": rec["task_id"], "full": bool(rec["full"]["correct"]), "full_tok": tok(rec["full"]["cum"]),
               "rule": bool(rule["correct"]), "rule_tok": tok(rule["cost"]), "gate": bool(gate["correct"]), "gate_tok": tok(gate["cost"]),
               "has_second": bool(second), "cands": []}
        passing = [dp for dp in rec["dps"] if dp["name"] in DP_NAMES and dp["features"].get("check_all_pass", 0.0) >= 1.0]
        if rec["dps"][0]["features"].get("has_check", 0.0) >= 1.0 and passing:
            oracle, seen = domain._oracle(task), {}
            for dp in passing:
                if dp["answer"] not in seen:
                    flags = properties(oracle, dp["answer"])
                    t2 = bool(evaluate_code({**task, "tests": second}, dp["answer"], timeout_sec=args.timeout).get("passed_all")) if second else True
                    seen[dp["answer"]] = {"t2_fail": not t2, **flags, "prop_fail": any(flags.values())}
                row["cands"].append({"dp": dp["name"], "right": bool(dp["correct"]), "tok": tok(dp["cum"]), **seen[dp["answer"]]})
        rows.append(row)
        if n % 40 == 0:
            print(f"[{n}/{len(records)}] checked", flush=True)

    def decide(row: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
        """Simple rule + extra checks: exit at the first candidate that raises none of the flags in `keys`."""
        if not row["cands"] or row["cands"][0]["dp"] != "first":  # first answer fails the visible test (or no test): the simple rule as it is
            return {"ok": row["rule"], "tok": row["rule_tok"], "stop": "as simple rule"}
        for c in row["cands"]:
            if not any(c[k] for k in keys):
                return {"ok": c["right"], "tok": c["tok"], "stop": c["dp"]}
        best = min(row["cands"], key=lambda c: sum(bool(c[k]) for k in keys))  # min keeps the earliest on ties
        return {"ok": best["right"], "tok": row["full_tok"], "stop": "rollback"}

    n = len(rows)
    with_second = sum(r["has_second"] for r in rows)
    print(f"\n== {name}  ({n} tasks) | no model calls | tasks with a second dataset test: {with_second}")
    first = [r["cands"][0] for r in rows if r["cands"] and r["cands"][0]["dp"] == "first"]
    wrong, right = [c for c in first if not c["right"]], [c for c in first if c["right"]]
    print(f"   First-agent answers that pass the visible test: {len(first)}  (really right {len(right)}, really wrong {len(wrong)})")
    print(f"      {'check that fails':<52}{'wrong caught':>14}{'right flagged':>15}")
    for label, key in [("second dataset test", "t2_fail"), ("property: crashes on most changed inputs", "crash"),
                       ("property: returns another kind of value", "type"), ("property: different result when run twice", "unstable"),
                       ("any property", "prop_fail")]:
        print(f"      {label:<52}{sum(c[key] for c in wrong):>8} of {len(wrong):<3}{sum(c[key] for c in right):>9} of {len(right):<3}")
    print(f"\n   {'policy':<60}{'right':>6}{'accuracy':>10}{'tokens':>8}{'p vs rule':>11}{'p vs full':>11}")
    rule_ok, full_ok = [r["rule"] for r in rows], [r["full"] for r in rows]
    variants = [("simple rule + second dataset test", ["t2_fail"]), ("simple rule + property checks", ["prop_fail"]),
                ("simple rule + second test + property checks", ["t2_fail", "prop_fail"])]
    outs = {label: [decide(r, keys) for r in rows] for label, keys in variants}
    table = [("full workflow", [(r["full"], r["full_tok"]) for r in rows]), ("simple rule", [(r["rule"], r["rule_tok"]) for r in rows])]
    table += [(label, [(o["ok"], o["tok"]) for o in outs[label]]) for label, _ in variants]
    table += [("for comparison: our gate (test at every stage)", [(r["gate"], r["gate_tok"]) for r in rows])]
    for label, pairs in table:
        ok = [bool(p[0]) for p in pairs]
        print(f"   {label:<60}{sum(ok):>6}{100.0 * sum(ok) / n:>9.2f}%{sum(p[1] for p in pairs) / n:>8.0f}"
              f"{mcnemar(ok, rule_ok):>11.2f}{mcnemar(ok, full_ok):>11.2f}")
    for label, _ in variants:
        stops: Dict[str, int] = {}
        for o in outs[label]:
            stops[o["stop"]] = stops.get(o["stop"], 0) + 1
        fixed = sum(o["ok"] and not g for o, g in zip(outs[label], rule_ok))
        broke = sum(g and not o["ok"] for o, g in zip(outs[label], rule_ok))
        print(f"   {label} -> stops: " + ", ".join(f"{k} {v}" for k, v in sorted(stops.items(), key=lambda kv: -kv[1]))
              + f" | fixed {fixed}, broke {broke} (against the simple rule)")
    if with_second and not name.endswith("_plus"):
        print("   NOTE: here the second test is also one of the grading tests, so its rows look better than they are. Trust the MBPP+ run.")
    out = Path(args.traces[0]) / "extra_checks.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"   Saved per-task results: {out}")


if __name__ == "__main__":
    main()
