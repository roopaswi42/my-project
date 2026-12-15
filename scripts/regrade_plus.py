#!/usr/bin/env python3
"""Re-grade saved code with the much larger EvalPlus test sets (MBPP+ or HumanEval+). CPU only, no model calls.

The workflow, the prompts and the visible test stay exactly as they were. Only the hidden grading becomes stricter:
an answer now counts as right only if it passed the original hidden tests AND passes the EvalPlus tests.
The result is a new run folder that every analysis script can read (domain name: code_plus or humaneval_plus).

  python scripts/regrade_plus.py --plus mbpp      --traces results/<code run>      --out results/plus_code_test
  python scripts/regrade_plus.py --plus humaneval --traces results/<humaneval run> --out results/plus_humaneval_test
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from las_mbpp.domains import get_domain  # noqa: E402
from las_mbpp.workflows.mbpp_las_distilbert import evaluate_code  # noqa: E402

SOURCES = {"mbpp": ("evalplus/mbppplus", "code"), "humaneval": ("evalplus/humanevalplus", "humaneval")}


def plus_tests(which: str) -> Dict[int, Dict[str, str]]:
    """task id -> {"test": the EvalPlus test program, "reference": EvalPlus's own solution, "setup": imports}."""
    from datasets import load_dataset

    out: Dict[int, Dict[str, str]] = {}
    for rec in load_dataset(SOURCES[which][0], split="test"):
        test = str(rec["test"])
        if which == "humaneval":
            name = str(rec["entry_point"])
            reference = str(rec["prompt"]) + str(rec["canonical_solution"])
            setup = ""
        else:
            name = ""
            reference = str(rec["code"])
            setup = "\n".join(rec.get("test_imports") or [])
        out[int(str(rec["task_id"]).split("/")[-1])] = {"test": test, "reference": reference, "setup": setup, "name": name}
    return out


def passes(task: Dict[str, Any], plus: Dict[str, str], code: str, timeout: float) -> bool:
    name = plus["name"] or task["function_name"]
    test = plus["test"]
    if "def check(" in test:  # HumanEval style: the test only defines check(); it still has to be called
        test = test + f"\n\ncheck({name})\n"
    probe = {"function_name": name, "setup_code": "\n".join(x for x in (task.get("setup_code", ""), plus["setup"]) if x), "tests": [test]}
    return bool(code) and bool(evaluate_code(probe, code, timeout_sec=timeout).get("passed_all"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-grade saved code with EvalPlus tests.")
    ap.add_argument("--plus", choices=sorted(SOURCES), required=True)
    ap.add_argument("--traces", nargs="+", required=True, help="Collect run folder(s) of the matching benchmark.")
    ap.add_argument("--out", type=Path, required=True, help="New run folder to write.")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    domain_name = SOURCES[args.plus][1]
    plus = plus_tests(args.plus)
    recs: List[Dict[str, Any]] = []
    for raw in args.traces:
        path = Path(raw) / "traces.jsonl" if Path(raw).is_dir() else Path(raw)
        recs += [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    recs = [r for r in recs if r.get("full") and r["domain"] == domain_name]
    domain = get_domain(domain_name)
    tasks = {(s, t["task_id"]): t for s in sorted({r["split"] for r in recs}) for t in domain.load_tasks(s, None, 1)}
    kept = [r for r in recs if int(r["task_id"]) in plus and (r["split"], r["task_id"]) in tasks]
    print(f"{args.plus}+: {len(plus)} tasks in EvalPlus | saved tasks: {len(recs)} | in both: {len(kept)}")

    # Safety check of the test format: EvalPlus's own solution must pass EvalPlus's tests.
    sample = kept[:: max(1, len(kept) // 40)][:40]
    with ThreadPoolExecutor(args.workers) as pool:
        ref_ok = list(pool.map(lambda r: passes(tasks[(r["split"], r["task_id"])], plus[int(r["task_id"])],
                                                plus[int(r["task_id"])]["reference"], args.timeout), sample))
    print(f"Safety check: EvalPlus's own solution passes its tests on {sum(ref_ok)} of {len(sample)} sampled tasks")
    if sum(ref_ok) < 0.8 * len(sample):
        sys.exit("STOP: the tests are not being run correctly (the reference solutions should pass). Nothing was written.")

    def slots(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Every place in a record that holds an answer and its 'correct' flag."""
        found = [rec["full"]] + list(rec["dps"]) + [dp["repair"] for dp in rec["dps"] if "repair" in dp]
        if isinstance(rec.get("returned"), dict):
            found.append(rec["returned"])
        return [s for s in found if "answer" in s and "correct" in s]

    jobs: Dict[Tuple[str, int, str], bool] = {}
    for rec in kept:
        for s in slots(rec):
            if s["correct"]:  # an answer that failed the original tests stays wrong
                jobs[(rec["split"], rec["task_id"], s["answer"])] = False
    keys = list(jobs)
    print(f"Running the EvalPlus tests on {len(keys)} distinct answers that passed the original tests ...", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for key, ok in zip(keys, pool.map(lambda k: passes(tasks[(k[0], k[1])], plus[int(k[1])], k[2], args.timeout), keys)):
            jobs[key] = ok

    before = {"first": 0, "full": 0}
    after = {"first": 0, "full": 0}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for rec in kept:
            before["first"] += bool(rec["dps"][0]["correct"])
            before["full"] += bool(rec["full"]["correct"])
            for s in slots(rec):
                s["correct"] = bool(s["correct"]) and jobs[(rec["split"], rec["task_id"], s["answer"])]
            after["first"] += bool(rec["dps"][0]["correct"])
            after["full"] += bool(rec["full"]["correct"])
            rec["domain"] = f"{domain_name}_plus"
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    n = max(1, len(kept))
    print(f"   {'':<16}{'original tests':>16}{'EvalPlus tests':>16}")
    for k in ("first", "full"):
        print(f"   {k + ' agent' if k == 'first' else 'full workflow':<16}{100 * before[k] / n:>15.2f}%{100 * after[k] / n:>15.2f}%")
    print(f"Answers that passed the original tests but fail EvalPlus: {sum(1 for v in jobs.values() if not v)} of {len(jobs)}")
    print(f"Written: {args.out / 'traces.jsonl'}  (domain name: {domain_name}_plus)")


if __name__ == "__main__":
    main()
