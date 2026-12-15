#!/usr/bin/env python3
"""Step 4 of the ladder for math: when the three first answers disagree, get NEW evidence instead of more debate.

For every such task in a saved collect run, ask the model for a short Python program that computes the answer,
run it, and return the agent's answer that the program agrees with. Compared, on the same hard tasks, with the
first agent, the majority, the simple rule and the full workflow.

  python scripts/hard_math.py --traces results/<math_train_run> --split train --model qwen2.5:7b --seed 1
  python scripts/hard_math.py --traces results/<math_test_run>  --split test  --model qwen2.5:7b --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
from las_mbpp.domains import get_domain  # noqa: E402
from las_mbpp.sandbox import run_isolated  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.workflows.skip_workflow import make_client  # noqa: E402

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
PROMPT = (
    "Write a short Python program that computes the answer to the problem below.\n"
    "Define a function solve() that takes no arguments and returns one number.\n"
    "Use plain arithmetic with clearly named variables. Do not print anything and do not read input.\n\n"
    "Problem:\n{question}\n\n"
    "Return only one Python code block."
)


class FakeProgramClient:
    """Stands in for the model in tests (--llm_api fake): a program that is right most of the time."""

    def __init__(self, task: Dict[str, Any], seed: int) -> None:
        self.task, self.rng = task, random.Random(f"{seed}/{task['task_id']}")

    def call(self, *, system_prompt: str, user_prompt: str, model: str) -> Dict[str, Any]:
        value = self.task["gold"] if self.rng.random() < 0.8 else self.task["gold"] + 3
        text = f"```python\ndef solve():\n    return {value!r}\n```"
        return {"ok": True, "error": "", "output_text": text, "latency_sec": 0.001,
                "usage": {"input_tokens": len(user_prompt) // 4, "output_tokens": len(text) // 4}}


def _run_program(code: str) -> float:
    scope: Dict[str, Any] = {"__name__": "program"}
    exec(code, scope)  # noqa: S102 - runs in a child process that is killed on timeout
    return float(scope["solve"]())


def program_value(text: str, timeout_sec: float) -> Optional[float]:
    blocks = FENCE.findall(text or "")
    code = blocks[-1] if blocks else (text or "")
    if "def solve" not in code:
        return None
    status, value = run_isolated(_run_program, (code,), timeout_sec)
    if status != "ok" or value is None or value != value or abs(value) == float("inf"):
        return None
    return float(value)


def mcnemar(a: List[bool], b: List[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n)


def tok(cost: Dict[str, float]) -> float:
    return cost["in_tok"] + cost["out_tok"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Program check for math tasks on which the first three answers disagree.")
    ap.add_argument("--traces", nargs="+", required=True, help="One math collect run (train or test).")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--domain", default="math", help="math (GSM8K) or math_hard (GSM-Hard).")
    ap.add_argument("--llm_api", default="ollama", help="ollama | fake")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n_programs", type=int, default=1, help="Programs asked for per hard task (the most common result is used).")
    ap.add_argument("--timeout_sec", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=None, help="Where to save the per-task results (JSON).")
    args = ap.parse_args()
    if args.seed is not None:
        os.environ["LAS_SEED"] = str(args.seed)

    domain = get_domain(args.domain)
    records = [r for r in load_records(args.traces) if r["domain"] == domain.name]
    tasks = {t["task_id"]: t for t in domain.load_tasks(args.split, None)}
    rows: List[Dict[str, Any]] = []
    for n, rec in enumerate(records, 1):
        task = tasks[rec["task_id"]]
        dps = {dp["name"]: dp for dp in rec["dps"]}
        round1 = dps["debate_initial"]
        rule = replay.run_policy(rec, simple_rule, DP_NAMES)
        row = {"task_id": rec["task_id"], "hard": round1["features"].get("unanimous", 0.0) < 1.0,
               "first": bool(dps["first"]["correct"]), "majority": bool(round1["correct"]), "rule": bool(rule["correct"]),
               "full": bool(rec["full"]["correct"]), "majority_tok": tok(round1["cum"]), "rule_tok": tok(rule["cost"]),
               "full_tok": tok(rec["full"]["cum"])}
        if row["hard"]:
            answers = [s["answer"] for s in rec["stages"] if s["stage"] == "debate_initial"]
            client = FakeProgramClient(task, args.seed or 0) if args.llm_api == "fake" else make_client(
                args.llm_api, domain, task, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
            values, extra = [], 0.0
            for k in range(args.n_programs):
                note = "" if k == 0 else f"\n\n(Independent attempt {k + 1}.)"
                res = client.call(system_prompt="You are a careful programmer.", user_prompt=PROMPT.format(question=task["question"]) + note, model=args.model)
                extra += float(res.get("usage", {}).get("input_tokens", 0)) + float(res.get("usage", {}).get("output_tokens", 0))
                value = program_value(res.get("output_text", ""), args.timeout_sec) if res.get("ok") else None
                if value is not None:
                    values.append(round(value, 6))
            prog = repr(Counter(values).most_common(1)[0][0]) if values else ""
            match = next((a for a in answers if a and prog and domain.same(task, a, prog)), "")
            row.update({
                "agents": answers, "program": prog, "any_agent_right": any(a and domain.correct(task, a) for a in answers),
                "program_right": bool(prog) and domain.correct(task, prog), "matched": bool(match),
                "pick": domain.correct(task, match or round1["answer"]),          # agent the program agrees with, else majority
                "pick_or_program": domain.correct(task, match or prog or round1["answer"]),  # ... else the program's own result
                "step4_tok": tok(round1["cum"]) + extra,
            })
            if n % 10 == 0:
                print(f"[{n}/{len(records)}] hard tasks so far: {sum(1 for x in rows if x['hard']) + 1}", flush=True)
        rows.append(row)

    hard = [r for r in rows if r["hard"]]
    easy = [r for r in rows if not r["hard"]]
    print(f"\n== {domain.name} {args.split}: {len(rows)} tasks | first three answers agree: {len(easy)} | disagree (hard): {len(hard)}")
    if not hard:
        return
    pct = lambda key, part: 100.0 * sum(bool(x[key]) for x in part) / len(part)  # noqa: E731
    mean = lambda key, part: sum(x[key] for x in part) / len(part)  # noqa: E731
    print(f"   On the {len(hard)} hard tasks: a correct answer among the three agents in {pct('any_agent_right', hard):.1f}% | "
          f"program runs and is right in {pct('program_right', hard):.1f}% | program agrees with some agent in {pct('matched', hard):.1f}%")
    print(f"   {'policy on the hard tasks':<52}{'right':>7}{'accuracy':>10}{'tokens':>9}{'p vs full':>11}{'p vs majority':>15}")
    full_ok, maj_ok = [x["full"] for x in hard], [x["majority"] for x in hard]
    table = [("first agent", "first", None), ("majority of the three first answers", "majority", "majority_tok"),
             ("simple rule", "rule", "rule_tok"), ("full workflow", "full", "full_tok"),
             ("STEP 4: agent the program agrees with, else majority", "pick", "step4_tok"),
             ("STEP 4b: ... else the program's own result", "pick_or_program", "step4_tok")]
    for name, key, cost in table:
        ok = [bool(x[key]) for x in hard]
        tokens = f"{mean(cost, hard):.0f}" if cost else "-"
        print(f"   {name:<52}{sum(ok):>7}{pct(key, hard):>9.1f}%{tokens:>9}{mcnemar(ok, full_ok):>11.2f}{mcnemar(ok, maj_ok):>15.2f}")
    n = len(rows)
    print(f"   Whole benchmark ({n} tasks), easy tasks stop at the agreed answer:")
    for name, key, cost in [("majority everywhere (L1m)", "majority", "majority_tok"), ("simple rule (L1)", "rule", "rule_tok"),
                            ("full workflow (L4)", "full", "full_tok"), ("ladder with STEP 4", "pick", "step4_tok"),
                            ("ladder with STEP 4b", "pick_or_program", "step4_tok")]:
        right = sum(bool(x[key]) for x in hard) + (sum(x["majority"] for x in easy) if key in ("pick", "pick_or_program") else sum(bool(x[key]) for x in easy))
        tokens = (sum(x[cost] for x in hard) + sum(x["majority_tok" if key in ("pick", "pick_or_program") else cost] for x in easy)) / n
        print(f"     {name:<50}{100.0 * right / n:>9.2f}%{tokens:>9.0f} tokens")
    out = args.out or Path(args.traces[0]) / f"hard_math_{args.split}.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"   Saved per-task results: {out}")


if __name__ == "__main__":
    main()
