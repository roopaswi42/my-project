#!/usr/bin/env python3
"""Compare several 'same answer' rules for code on saved traces. CPU only, no model calls.

For the simple policy (first agent; repair only if the visible test fails) it recomputes whether the stopped
answer and the full-workflow answer count as 'the same' under each rule, and shows how often each rule
  * raises a false alarm  (both answers are correct, yet the rule says they differ)
  * catches a real change (exactly one of the two answers is correct, and the rule says they differ)

  python scripts/recheck_equivalence.py --traces results/<collect_code_test_run>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from las_mbpp.domains import get_domain  # noqa: E402
from las_mbpp.skip.equivalence import calls_from_tests  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402


def is_ok(item: str) -> bool:
    return item.startswith('["ok"')


def rule_strict(a: Sequence[str], b: Sequence[str], n_visible: int) -> bool:
    return list(a) == list(b)


def rule_both_return(a: Sequence[str], b: Sequence[str], n_visible: int) -> bool:
    """Ignore probe inputs on which either program raises or times out."""
    pairs = [(x, y) for x, y in zip(a, b) if is_ok(x) and is_ok(y)]
    return all(x == y for x, y in pairs) if pairs else list(a[:n_visible]) == list(b[:n_visible])


def rule_visible_only(a: Sequence[str], b: Sequence[str], n_visible: int) -> bool:
    """Compare only on the inputs taken from the visible tests."""
    return list(a[:n_visible]) == list(b[:n_visible])


def make_rule_share(share: float) -> Callable[[Sequence[str], Sequence[str], int], bool]:
    def rule(a: Sequence[str], b: Sequence[str], n_visible: int) -> bool:
        return (sum(x == y for x, y in zip(a, b)) / len(a) >= share) if a else True

    return rule


RULES: Dict[str, Callable[[Sequence[str], Sequence[str], int], bool]] = {
    "strict (current): equal on every probe": rule_strict,
    "equal wherever both return a value": rule_both_return,
    "equal on at least 80% of probes": make_rule_share(0.8),
    "equal on at least 50% of probes": make_rule_share(0.5),
    "equal on the visible-test inputs only": rule_visible_only,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare 'same answer' rules for code.")
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--visible_tests_k", type=int, default=1)
    args = ap.parse_args()

    records = [r for r in load_records(args.traces) if r["domain"] == "code"]
    domain = get_domain("code")
    tasks = {}
    for split in sorted({r["split"] for r in records}):
        for task in domain.load_tasks(split, visible_k=args.visible_tests_k):
            tasks[(split, str(task["task_id"]))] = task

    rows: List[Dict[str, object]] = []
    for rec in records:
        task = tasks[(rec["split"], str(rec["task_id"]))]
        dp = rec["dps"][0]
        if dp["features"].get("check_all_pass", 0.0) >= 1.0 or "repair" not in dp:
            stop_answer, stop_ok = dp["answer"], bool(dp["correct"])
        else:
            stop_answer, stop_ok = dp["repair"]["answer"], bool(dp["repair"]["correct"])
        oracle = domain._oracle(task)
        n_visible = len(calls_from_tests(task["tests"], task["function_name"]))
        rows.append({"a": oracle.signature(stop_answer), "b": oracle.signature(rec["full"]["answer"]),
                     "n_visible": n_visible, "stop_ok": stop_ok, "full_ok": bool(rec["full"]["correct"])})

    n = len(rows)
    both_right = [r for r in rows if r["stop_ok"] and r["full_ok"]]
    both_wrong = [r for r in rows if not r["stop_ok"] and not r["full_ok"]]
    real = [r for r in rows if r["stop_ok"] != r["full_ok"]]
    print(f"{n} tasks | both answers correct: {len(both_right)} | both wrong: {len(both_wrong)} | exactly one correct: {len(real)}")
    print(f"mean probe inputs per task: {sum(len(r['a']) for r in rows) / n:.1f}\n")
    print(f"{'rule':<40}{'changed %':>10}{'false alarms':>14}{'both wrong, differ':>20}{'real changes caught':>21}")
    for name, rule in RULES.items():
        def differ(r: Dict[str, object]) -> bool:
            return not rule(r["a"], r["b"], int(r["n_visible"]))

        changed = sum(differ(r) for r in rows)
        print(f"{name:<40}{100 * changed / n:>9.1f}%{sum(differ(r) for r in both_right):>9} of {len(both_right):<3}"
              f"{sum(differ(r) for r in both_wrong):>14} of {len(both_wrong):<3}{sum(differ(r) for r in real):>15} of {len(real):<3}")
    print("\nA good rule has few false alarms and still catches most real changes.")


if __name__ == "__main__":
    main()