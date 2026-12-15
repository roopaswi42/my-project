#!/usr/bin/env python3
"""Extensive testing before exit: one LLM call writes extra test cases (input and expected output) for the task.

For code tasks in a saved run. The judge sees only the task and the example test, never the solution.
At every stage whose answer passes the visible test, the answer is run on the judge's tests:
  failed tests <= allowed  -> exit
  otherwise                -> go on to the next stage and test again
If no stage is accepted, the saved answer with the fewest failed tests is returned (rollback).
The judge's tests are cached, so a second run (or the EvalPlus-graded copy of the same run) costs no model calls.

  python scripts/judge_tests.py --traces results/2026*_c7_code_test_s1 --model qwen2.5:7b --seed 1
  python scripts/judge_tests.py --traces results/plus_c7_code_test_s1  --model qwen2.5:7b --seed 1   # reuses the cache
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
from ladder import escalate, mcnemar  # noqa: E402
from las_mbpp.domains import get_domain  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.workflows.mbpp_las_distilbert import evaluate_code  # noqa: E402
from las_mbpp.workflows.skip_workflow import make_client  # noqa: E402

SYSTEM = "You are a careful software tester. You write test cases. You never write the solution."
PROMPT = (
    "Task:\n{question}\n\n"
    "Example test:\n{tests}\n\n"
    "Write {k} more test cases for this task in the same format as the example: one `assert` per line, "
    "calling `{fn}` with a concrete input and comparing with the exact expected output.\n"
    "Cover different kinds of inputs: typical values, small or empty inputs where they are valid, negative numbers, "
    "duplicates and boundary values.\n"
    "Work out every expected output carefully by hand from the task description. "
    "Only use inputs whose correct output you are sure of.\n"
    "Return only one Python code block with the assert lines and nothing else."
)
TICKS = "`" * 3
FENCE = re.compile(TICKS + r"(?:python|py)?\s*\n(.*?)" + TICKS, re.S)


class FakeTester:
    """Stands in for the model in tests (--llm_api fake): the hidden tests, sometimes with one wrong expected output."""

    def __init__(self, task: Dict[str, Any]) -> None:
        self.task, self.rng = task, random.Random(str(task["task_id"]))

    def call(self, *, system_prompt: str, user_prompt: str, model: str) -> Dict[str, Any]:
        lines = [t for t in self.task["all_tests"] if t.strip().startswith("assert") and "\n" not in t.strip()]
        if self.rng.random() < 0.3:
            lines.append(f"assert {self.task['function_name']}(1) == 'wrong on purpose'")
        text = TICKS + "python\n" + "\n".join(lines) + "\n" + TICKS
        return {"ok": True, "output_text": text, "usage": {"input_tokens": len(user_prompt) // 4, "output_tokens": len(text) // 4}}


def parse_tests(text: str, fn: str, visible: List[str], k: int) -> List[str]:
    blocks = FENCE.findall(text or "")
    body = blocks[-1] if blocks else (text or "")
    seen, out = {v.strip() for v in visible}, []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("assert") or f"{fn}(" not in line or line in seen:
            continue
        try:
            ast.parse(line)
        except SyntaxError:
            continue
        seen.add(line)
        out.append(line)
    return out[:k]


def tok(cost: Dict[str, float]) -> float:
    return cost["in_tok"] + cost["out_tok"]


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM-written test cases as a second check before exit, on saved code runs.")
    ap.add_argument("--traces", nargs="+", required=True, help="One code run: MBPP, HumanEval, or their EvalPlus-graded copies.")
    ap.add_argument("--llm_api", default="ollama", help="ollama | fake")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--n_tests", type=int, default=8, help="Test cases the judge is asked for.")
    ap.add_argument("--max_tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--cache", type=Path, default=ROOT / "artifacts" / "skip" / "judge_tests.json")
    args = ap.parse_args()
    if args.seed is not None:
        os.environ["LAS_SEED"] = str(args.seed)

    records = load_records(args.traces)
    name = records[0]["domain"]
    base = name.replace("_plus", "")
    domain = get_domain(base)
    if not getattr(domain, "has_check", False):
        raise SystemExit(f"'{name}' has no visible test. This script is for code runs.")
    tasks = {(s, t["task_id"]): t for s in sorted({r["split"] for r in records}) for t in domain.load_tasks(s, None, 1)}
    cache: Dict[str, Dict[str, Any]] = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    new_calls = 0

    def judge_tests(task: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal new_calls
        key = f"{base}/{args.model}/{args.n_tests}/{task['task_id']}"
        if key not in cache:
            client = FakeTester(task) if args.llm_api == "fake" else make_client(
                args.llm_api, domain, task, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
            prompt = PROMPT.format(question=task["question"].strip(), tests="\n".join(task["tests"]), k=args.n_tests, fn=task["function_name"])
            res = client.call(system_prompt=SYSTEM, user_prompt=prompt, model=args.model)
            text = (res.get("output_text", "") or "") if res.get("ok", True) else ""
            usage = res.get("usage", {}) or {}
            tests = parse_tests(text, task["function_name"], task["tests"], args.n_tests)
            ref = evaluate_code({**task, "tests": tests}, task.get("reference_code", ""), timeout_sec=args.timeout) if tests else {}
            cache[key] = {"tests": tests, "tok": float(usage.get("input_tokens", 0)) + float(usage.get("output_tokens", 0)),
                          "valid": int(ref.get("pass_count", 0) or 0)}  # 'valid' uses the reference solution: for the report only
            new_calls += 1
        return cache[key]

    rows: List[Dict[str, Any]] = []
    for n, rec in enumerate(records, 1):
        task = tasks[(rec["split"], rec["task_id"])]
        gate = replay.run_policy(rec, escalate, DP_NAMES)
        rule = replay.run_policy(rec, simple_rule, DP_NAMES)
        row = {"task_id": rec["task_id"], "full": bool(rec["full"]["correct"]), "full_tok": tok(rec["full"]["cum"]),
               "rule": bool(rule["correct"]), "rule_tok": tok(rule["cost"]), "gate": bool(gate["correct"]), "gate_tok": tok(gate["cost"]),
               "n_tests": 0, "n_valid": 0, "cands": []}
        passing = [dp for dp in rec["dps"] if dp["name"] in DP_NAMES and dp["features"].get("check_all_pass", 0.0) >= 1.0]
        if rec["dps"][0]["features"].get("has_check", 0.0) >= 1.0 and passing:
            jt = judge_tests(task)
            row.update({"n_tests": len(jt["tests"]), "n_valid": jt["valid"], "judge_tok": jt["tok"]})
            fails: Dict[str, int] = {}
            for dp in passing:
                if dp["answer"] not in fails:
                    res = evaluate_code({**task, "tests": jt["tests"]}, dp["answer"], timeout_sec=args.timeout) if jt["tests"] else {}
                    fails[dp["answer"]] = len(jt["tests"]) - int(res.get("pass_count", 0) or 0)
                row["cands"].append({"dp": dp["name"], "right": bool(dp["correct"]), "failed": fails[dp["answer"]], "tok": tok(dp["cum"])})
        rows.append(row)
        if n % 20 == 0:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            args.cache.write_text(json.dumps(cache))
            print(f"[{n}/{len(records)}] new judge calls so far: {new_calls}", flush=True)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.cache.write_text(json.dumps(cache))

    def decide(row: Dict[str, Any], allowed: int) -> Dict[str, Any]:
        """Exit at the first candidate with at most `allowed` failed judge tests; else the candidate with the fewest."""
        if not row["cands"]:  # nothing passed the visible test (or the task has none): same as our gate
            return {"ok": row["gate"], "tok": row["gate_tok"], "stop": "as gate"}
        for c in row["cands"]:
            if c["failed"] <= allowed:
                return {"ok": c["right"], "tok": c["tok"] + row["judge_tok"], "stop": c["dp"]}
        best = min(row["cands"], key=lambda c: c["failed"])  # min keeps the earliest on ties
        return {"ok": best["right"], "tok": row["full_tok"] + row["judge_tok"], "stop": "rollback"}

    n = len(rows)
    tested = [r for r in rows if r["cands"]]
    total, valid = sum(r["n_tests"] for r in tested), sum(r["n_valid"] for r in tested)
    print(f"\n== {name}  ({n} tasks) | judge: {args.model} | new judge calls: {new_calls} (the rest came from the cache)")
    print(f"   Judge tests: {total / max(1, len(tested)):.1f} per task on {len(tested)} tasks | no usable test on {sum(r['n_tests'] == 0 for r in tested)} tasks")
    print(f"   Quality of the judge's tests: the dataset's reference solution passes {valid} of {total} ({100.0 * valid / max(1, total):.1f}%)"
          f"  <- the rest have a wrong expected output")
    first = [r["cands"][0] for r in tested if r["cands"][0]["dp"] == "first"]
    wrong, right = [c for c in first if not c["right"]], [c for c in first if c["right"]]
    print(f"   First-agent answers that pass the visible test: {len(first)}  (really right {len(right)}, really wrong {len(wrong)})")
    for allowed in (0, 1, 2):
        print(f"      more than {allowed} judge test(s) failed: {sum(c['failed'] > allowed for c in wrong)} of the {len(wrong)} wrong answers (caught), "
              f"{sum(c['failed'] > allowed for c in right)} of the {len(right)} right answers (false alarms)")
    print(f"\n   {'policy':<60}{'right':>6}{'accuracy':>10}{'tokens':>8}{'p vs gate':>11}{'p vs full':>11}")
    gate_ok, full_ok = [r["gate"] for r in rows], [r["full"] for r in rows]
    table = [("full workflow", [(r["full"], r["full_tok"]) for r in rows]), ("simple rule", [(r["rule"], r["rule_tok"]) for r in rows]),
             ("our gate: stop at the first answer that passes the test", [(r["gate"], r["gate_tok"]) for r in rows])]
    outs = {a: [decide(r, a) for r in rows] for a in (0, 1, 2)}
    for a in (0, 1, 2):
        label = "our gate + judge tests, all must pass" if a == 0 else f"our gate + judge tests, up to {a} may fail"
        table.append((label, [(o["ok"], o["tok"]) for o in outs[a]]))
    for label, pairs in table:
        ok = [bool(p[0]) for p in pairs]
        print(f"   {label:<60}{sum(ok):>6}{100.0 * sum(ok) / n:>9.2f}%{sum(p[1] for p in pairs) / n:>8.0f}"
              f"{mcnemar(ok, gate_ok):>11.2f}{mcnemar(ok, full_ok):>11.2f}")
    for a in (0, 1, 2):
        stops: Dict[str, int] = {}
        for o in outs[a]:
            stops[o["stop"]] = stops.get(o["stop"], 0) + 1
        fixed = sum(o["ok"] and not g for o, g in zip(outs[a], gate_ok))
        broke = sum(g and not o["ok"] for o, g in zip(outs[a], gate_ok))
        print(f"   up to {a} may fail -> stops: " + ", ".join(f"{k} {v}" for k, v in sorted(stops.items(), key=lambda kv: -kv[1]))
              + f" | fixed {fixed}, broke {broke} (against our gate)")
    out = Path(args.traces[0]) / "judge_tests.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"   Saved per-task results: {out}")


if __name__ == "__main__":
    main()
