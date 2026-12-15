#!/usr/bin/env python3
"""Save the answers from the debate and exit when a later answer agrees with them. CPU only.

For tasks with no test (math).
--saved round1 (default): the three round-1 answers are saved. If all three agree, stop. Otherwise every later
    stage's answer (round 2, consensus, reflection, verification) is compared with the three saved answers, and the
    workflow stops when it matches at least K of them.
--saved all: every answer produced so far is saved; stop when the most common one has K supporters.
If no stage ever qualifies, the task ends with (a) the full workflow's answer, or (b) the most supported saved answer.

  python scripts/pool_gate.py --traces results/2026*_c7_math_test_s1 results/2026*_c7_mathhard_test_s1
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ladder import mcnemar  # noqa: E402
from las_mbpp.domains import get_domain  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402

STAGES = ["debate_initial", "debate_final", "consensus", "reflection", "verification"]


def tok(cost: Dict[str, float]) -> float:
    return float(cost["in_tok"]) + float(cost["out_tok"])


def leader(domain: Any, task: Dict[str, Any], pool: List[str]) -> Tuple[str, int]:
    """The saved answer with the most supporters (answers that are equal to it), and how many."""
    best, best_n = "", 0
    for a in pool:
        n = sum(1 for b in pool if domain.same(task, a, b))
        if n > best_n:
            best, best_n = a, n
    return best, best_n


def main() -> None:
    ap = argparse.ArgumentParser(description="Exit when a later answer agrees with the saved debate answers.")
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=None)
    ap.add_argument("--saved", choices=["round1", "all"], default="round1",
                    help="round1: only the three round-1 answers are saved and every later answer is checked against them. "
                         "all: every answer produced so far is saved and counted.")
    args = ap.parse_args()
    recs = load_records(args.traces)
    args.ks = args.ks or ([1, 2] if args.saved == "round1" else [2, 3, 4, 5])
    print("Saved answers: " + ("the three round-1 answers only; a later answer must match K of them" if args.saved == "round1"
                               else "every answer so far; the most common one must have K supporters"))
    print("K = supporters needed. p full / p maj = exact McNemar test against the full workflow / the majority after round 1.\n")
    for dom in sorted({r["domain"] for r in recs}):
        part = [r for r in recs if r["domain"] == dom]
        domain = get_domain(dom)
        if getattr(domain, "has_check", False):
            print(f"== {dom}: skipped (tasks with a test use the test at every stage instead)\n")
            continue
        tasks = {(s, t["task_id"]): t for s in sorted({r["split"] for r in part}) for t in domain.load_tasks(s, None, 1)}
        n = len(part)
        rows: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for rec in part:
            task = tasks[(rec["split"], rec["task_id"])]
            dps = {dp["name"]: dp for dp in rec["dps"]}
            full = {"ok": bool(rec["full"]["correct"]), "tok": tok(rec["full"]["cum"]), "calls": rec["full"]["cum"]["calls"], "at": "end"}
            rows["full workflow"].append(full)
            maj = dps["debate_initial"]
            rows["majority after round 1"].append({"ok": bool(maj["correct"]), "tok": tok(maj["cum"]), "calls": maj["cum"]["calls"], "at": "debate_initial"})
            for k in args.ks:
                pool: List[str] = []
                done = None
                for stage in STAGES:
                    if args.saved == "round1":
                        if stage == "debate_initial":   # save the three answers; stop now only if all three agree
                            pool = [s["answer"] for s in rec["stages"] if s["stage"] == stage and s["answer"]]
                            best, support = leader(domain, task, pool)
                            support = support if support >= 3 else 0
                        else:                           # a later answer: how many of the three saved answers does it match?
                            best = dps[stage]["answer"]
                            support = sum(1 for b in pool if best and domain.same(task, best, b)) if best else 0
                            support = support if support >= k else 0
                        if support:
                            done = {"ok": bool(domain.correct(task, best)), "tok": tok(dps[stage]["cum"]), "calls": dps[stage]["cum"]["calls"], "at": stage}
                            break
                        continue
                    if stage.startswith("debate"):
                        pool += [s["answer"] for s in rec["stages"] if s["stage"] == stage and s["answer"]]
                    elif dps[stage]["answer"]:
                        pool.append(dps[stage]["answer"])
                    best, support = leader(domain, task, pool)
                    if support >= k:
                        done = {"ok": bool(domain.correct(task, best)), "tok": tok(dps[stage]["cum"]), "calls": dps[stage]["cum"]["calls"], "at": stage}
                        break
                best, _ = leader(domain, task, pool)
                rows[f"K={k}, else the full workflow's answer"].append(done or full)
                rows[f"K={k}, else the most supported saved answer"].append(done or {**full, "ok": bool(best) and bool(domain.correct(task, best))})
        ok = {name: [o["ok"] for o in v] for name, v in rows.items()}
        print(f"== {dom}  ({n} tasks)")
        print(f"   {'policy':<50}{'accuracy':>9}{'vs full':>9}{'p full':>8}{'vs maj':>8}{'p maj':>7}{'tokens':>8}{'calls':>7}   stops at")
        for name, v in rows.items():
            where = collections.Counter(o["at"] for o in v)
            stops = ", ".join(f"{s.replace('debate_initial', 'round1').replace('debate_final', 'round2')} {where[s]}" for s in STAGES + ["end"] if where.get(s))
            print(f"   {name:<50}{100 * sum(ok[name]) / n:>8.2f}%{100 * (sum(ok[name]) - sum(ok['full workflow'])) / n:>+9.2f}{mcnemar(ok[name], ok['full workflow']):>8.2f}"
                  f"{100 * (sum(ok[name]) - sum(ok['majority after round 1'])) / n:>+8.2f}{mcnemar(ok[name], ok['majority after round 1']):>7.2f}"
                  f"{sum(o['tok'] for o in v) / n:>8.0f}{sum(o['calls'] for o in v) / n:>7.2f}   {stops}")
        print()


if __name__ == "__main__":
    main()
