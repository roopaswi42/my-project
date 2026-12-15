#!/usr/bin/env python3
"""Domain-agnostic multi-agent workflow with decision points.

Collect mode (this file's main): run the FULL workflow on every task and save, for every decision point,
the provisional answer, its features, its cost so far, and whether the later stages changed it.
Those traces train the stop controller and feed every replay ablation.

  python -m las_mbpp.workflows.skip_workflow --domain code --split train --run_name collect_code_train
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from las_mbpp.domains import get_domain
from las_mbpp.domains.base import Domain, stable_hash
from las_mbpp.skip.features import DP_NAMES, build_features, pick_provisional
from las_mbpp.skip.program_check import PROGRAM_PROMPT, PROGRAM_SYSTEM, TICKS, program_answer  # LIVE_POLICIES_PATCH
from las_mbpp.skip.vetoes import fired

AGENTS = ["A", "B", "C"]
COST_KEYS = ["calls", "in_tok", "out_tok", "llm_sec"]


class FakeClient:
    """Canned replies for pipeline tests without a GPU (--llm_api fake)."""

    def __init__(self, domain: Domain, task: Dict[str, Any], seed: int) -> None:
        self.domain, self.task = domain, task
        self.rng = random.Random(stable_hash(f"{seed}/{domain.name}/{task['task_id']}"))

    def call(self, *, system_prompt: str, user_prompt: str, model: str) -> Dict[str, Any]:
        if "selected_agent" in user_prompt:
            text = json.dumps({"selected_agent": self.rng.choice(AGENTS), "reason": "fake"})
        elif "YES or NO" in user_prompt:
            text = "YES" if self.rng.random() < 0.8 else "NO"
        elif "function solve()" in user_prompt:
            value = self.task.get("gold", 0) if self.rng.random() < 0.8 else 12345
            text = f"{TICKS}python\ndef solve():\n    return {value!r}\n{TICKS}"
        else:
            text = self.domain.fake_output(self.task, self.rng)
        n_in, n_out = len(system_prompt + user_prompt) // 4, max(1, len(text) // 4)
        return {"ok": True, "error": "", "output_text": text, "latency_sec": 0.001,
                "usage": {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out}}


def make_client(llm_api: str, domain: Domain, task: Dict[str, Any], *, max_tokens: int, temperature: float, seed: Optional[int]) -> Any:
    if llm_api == "fake":
        return FakeClient(domain, task, seed or 0)
    from las_mbpp.workflows.mbpp_las_distilbert import create_llm_client

    return create_llm_client(
        llm_api=llm_api, max_tokens=max_tokens, temperature=temperature,
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"), anthropic_base_url=os.environ.get("ANTHROPIC_BASE_URL"),
        ark_api_key=os.environ.get("ARK_API_KEY"), ark_base_url=os.environ.get("ARK_BASE_URL"),
    )


def parse_choice(raw: str) -> Optional[str]:
    match = re.search(r'"selected_agent"\s*:\s*"?\s*([A-Ca-c])', raw or "")
    if not match:
        match = re.search(r"(?<![A-Za-z])([ABC])(?![A-Za-z])", raw or "")
    return match.group(1).upper() if match else None


def parse_vote(raw: str) -> bool:
    """True only for a clear YES. Anything unreadable counts as NO."""
    match = re.search(r"\b(yes|no)\b", (raw or "").lower())
    return bool(match) and match.group(1) == "yes"


def run_workflow(
    *,
    domain: Domain,
    task: Dict[str, Any],
    client: Any,
    model: str,
    repair_mode: str = "always",
    branch_dps: Sequence[str] = ("first",),
    decide: Optional[Callable[[Dict[str, Any]], str]] = None,
    force_full: bool = True,
) -> Dict[str, Any]:
    """Run one task.

    decide(dp) -> "continue" | "exit" | "repair" is the stop controller; None means "never stop" (collect mode).
    force_full=True keeps running after the controller stops, so the full-workflow answer is observed (an audit).
    """
    t_start = time.perf_counter()
    cum: Dict[str, float] = {key: 0.0 for key in COST_KEYS}
    stages: List[Dict[str, Any]] = []
    dps: List[Dict[str, Any]] = []
    history: List[str] = []
    overhead = [0.0]
    repair_cache: Dict[str, Dict[str, Any]] = {}
    vote_cache: Dict[str, Dict[str, Any]] = {}
    # per-task switches: a domain may have tasks with and without a runnable check
    has_check = bool(domain.task_has_check(task)) if hasattr(domain, "task_has_check") else bool(domain.has_check)
    can_vote = bool(domain.wants_vote(task)) if hasattr(domain, "wants_vote") else False
    carry: Dict[str, float] = {key: 0.0 for key in COST_KEYS}  # vote calls made for the controller on this task

    def same(a: str, b: str) -> bool:
        return domain.same(task, a, b)

    def call(stage: str, agent: str, prompt: str, system: Optional[str] = None) -> Dict[str, Any]:
        res = client.call(system_prompt=system or domain.system_prompt, user_prompt=prompt, model=model)
        usage = res.get("usage", {})
        cum["calls"] += 1
        cum["in_tok"] += float(usage.get("input_tokens", 0) or 0)
        cum["out_tok"] += float(usage.get("output_tokens", 0) or 0)
        cum["llm_sec"] += float(res.get("latency_sec", 0.0) or 0.0)
        text = res.get("output_text") or ""
        answer = "" if stage in ("consensus", "vote", "program") else domain.extract(task, text)
        stages.append({"stage": stage, "agent": agent, "in_tok": usage.get("input_tokens", 0),
                       "out_tok": usage.get("output_tokens", 0), "llm_sec": res.get("latency_sec", 0.0),
                       "error": res.get("error", ""), "answer": answer, "raw_tail": text[-400:]})
        return {"raw": text, "answer": answer, "text": domain.shown(task, text, answer),
                "out_tok": float(usage.get("output_tokens", 0) or 0)}

    def keep(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
        """A stage that produced no readable answer does not destroy the answer it was given."""
        return new if new["answer"] else {**old, "out_tok": new["out_tok"]}

    def repair(answer: str) -> Dict[str, Any]:
        """Check the answer, then one repair call (always, or only when the check fails). Cached per answer."""
        if answer not in repair_cache:
            before = dict(cum)
            passed = domain.evidence(task, answer).get("check_all_pass", 0.0) >= 1.0
            out = answer
            if repair_mode == "always" or not passed:
                feedback = domain.check_feedback(task, answer)
                out = call("repair", "repair_agent", domain.prompt("repair", task, current=answer, feedback=feedback))["answer"] or answer
            extra = {key: cum[key] - before[key] for key in COST_KEYS}
            cum.update(before)  # a repair is charged only to the path that uses it
            repair_cache[answer] = {"answer": out, "extra": extra}
        return repair_cache[answer]

    def vote(answer: str) -> Dict[str, Any]:
        """All three agents say YES or NO to one answer. Cached per answer; charged only to the path that uses it."""
        if answer not in vote_cache:
            before = dict(cum)
            yes = [parse_vote(call("vote", agent, domain.prompt("vote", task, agent=agent, current=answer))["raw"]) for agent in AGENTS]
            extra = {key: cum[key] - before[key] for key in COST_KEYS}
            cum.update(before)
            vote_cache[answer] = {"yes": yes, "all_yes": bool(answer) and all(yes), "extra": extra}
        return vote_cache[answer]

    def add(cost: Dict[str, float], extra: Dict[str, float]) -> Dict[str, float]:
        return {key: cost[key] + extra[key] for key in COST_KEYS}

    policy: Optional[Dict[str, Any]] = None

    def decision_point(name: str, cands: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Record a decision point; returns the provisional candidate. Sets `policy` on the first stop."""
        nonlocal policy, carry
        t0 = time.perf_counter()
        answers = [c["answer"] for c in cands]
        prov = cands[pick_provisional(answers, same)]
        feats = build_features(
            dp_name=name, answers=answers, provisional=prov["answer"], history=history, same=same,
            evidence=domain.evidence(task, prov["answer"]), question_len=len(domain.question(task)),
            last_out_tokens=cands[-1]["out_tok"],
        )
        overhead[0] += time.perf_counter() - t0
        dp = {"name": name, "index": len(dps), "answer": prov["answer"], "features": feats,
              "vetoes": fired(feats), "cum": dict(cum), "overhead_sec": overhead[0]}
        if can_vote:
            dp["can_vote"] = True
        dps.append(dp)
        history.append(prov["answer"])
        if decide is not None and policy is None:
            action = decide(dp)
            if action == "repair" and not has_check:
                action = "exit"
            if action == "program" and not domain.name.startswith("math"):
                action = "exit"
            if action == "vote":
                if can_vote and name == "first":
                    res = vote(prov["answer"])
                    dp["vote"] = {"yes": res["yes"], "all_yes": res["all_yes"], "extra": res["extra"]}
                    carry = add(carry, res["extra"])
                    if res["all_yes"]:
                        policy = {"action": "vote", "dp": name, "dp_index": dp["index"], "answer": prov["answer"],
                                  "cum": add(cum, res["extra"])}
                action = "continue"
            if action == "exit":
                policy = {"action": "exit", "dp": name, "dp_index": dp["index"], "answer": prov["answer"], "cum": dict(cum)}
            elif action == "repair":
                rep = repair(prov["answer"])
                policy = {"action": "repair", "dp": name, "dp_index": dp["index"], "answer": rep["answer"],
                          "cum": add(cum, rep["extra"])}
            elif action == "program":  # math: new evidence (a program) instead of more debate
                res = call("program", "program_agent", PROGRAM_PROMPT.format(question=domain.question(task)), system=PROGRAM_SYSTEM)
                prog = program_answer(res["raw"])
                match = next((a for a in answers if a and prog and same(a, prog)), "")
                dp["program"] = {"result": prog, "matched": bool(match)}
                policy = {"action": "program", "dp": name, "dp_index": dp["index"], "answer": match or prov["answer"], "cum": dict(cum)}
        return prov

    def stopped() -> bool:
        return policy is not None and not force_full

    full: Optional[Dict[str, Any]] = None
    while True:  # one pass; `break` leaves as soon as the controller stops and no audit is wanted
        initial: Dict[str, Dict[str, Any]] = {}
        for agent in AGENTS:
            initial[agent] = call("debate_initial", agent, domain.prompt("initial", task, agent=agent))
            if agent == AGENTS[0]:
                decision_point("first", [initial[agent]])
                if stopped():
                    break
        if stopped():
            break
        decision_point("debate_initial", [initial[a] for a in AGENTS])
        if stopped():
            break

        final: Dict[str, Dict[str, Any]] = {}
        for agent in AGENTS:
            peers = {b: initial[b]["text"] for b in AGENTS if b != agent}
            out = call("debate_final", agent, domain.prompt("revise", task, agent=agent, own=initial[agent]["text"], peers=peers))
            final[agent] = keep(out, initial[agent])
        majority = decision_point("debate_final", [final[a] for a in AGENTS])
        if stopped():
            break

        choice = parse_choice(call(
            "consensus", "consensus_agent",
            domain.prompt("consensus", task, candidates={a: final[a]["text"] for a in AGENTS}),
            system=domain.consensus_system_prompt,
        )["raw"])
        current = final[choice] if choice in final else majority
        decision_point("consensus", [current])
        if stopped():
            break

        current = keep(call("reflection", "reflection_agent", domain.prompt("reflect", task, current=current["text"])), current)
        decision_point("reflection", [current])
        if stopped():
            break

        current = keep(call("verification", "verification_agent", domain.prompt("verify", task, current=current["text"])), current)
        decision_point("verification", [current])
        if stopped():
            break

        if has_check:
            rep = repair(current["answer"])
            full = {"answer": rep["answer"], "cum": add(cum, rep["extra"])}
        else:
            full = {"answer": current["answer"], "cum": dict(cum)}
        break

    if full is not None:
        full["correct"] = domain.correct(task, full["answer"])
        for dp in dps:
            dp["same_as_final"] = same(dp["answer"], full["answer"])
            dp["same_text_as_final"] = bool(dp["answer"]) and dp["answer"].strip() == full["answer"].strip()
            dp["correct"] = domain.correct(task, dp["answer"])
            if has_check and (dp["name"] in branch_dps or dp["answer"] in repair_cache):
                rep = repair(dp["answer"])
                dp["repair"] = {"answer": rep["answer"], "extra": rep["extra"],
                                "same_as_final": same(rep["answer"], full["answer"]),
                                "correct": domain.correct(task, rep["answer"])}
        if can_vote and dps and "vote" not in dps[0] and "first" in branch_dps:  # record the vote branch for replay
            res = vote(dps[0]["answer"])
            dps[0]["vote"] = {"yes": res["yes"], "all_yes": res["all_yes"], "extra": res["extra"]}
    if policy is not None:
        policy["correct"] = domain.correct(task, policy["answer"])
        if full is not None:
            policy["same_as_final"] = same(policy["answer"], full["answer"])

    if full is not None:  # an audited or uncontrolled run returns the full-workflow answer
        returned = {"source": "full", "answer": full["answer"], "correct": full["correct"], "cum": dict(full["cum"])}
        if policy is not None and policy["action"] == "repair":
            returned["cum"] = add(returned["cum"], repair(dps[policy["dp_index"]]["answer"])["extra"])
        returned["cum"] = add(returned["cum"], carry)  # votes asked for by the controller are paid for either way
    else:
        returned = {"source": "policy", "answer": policy["answer"], "correct": policy["correct"], "cum": dict(policy["cum"])}

    return {"domain": domain.name, "split": task.get("split", ""), "task_id": task["task_id"], "dps": dps,
            "full": full, "policy": policy, "returned": returned, "stages": stages,
            "overhead_sec": overhead[0], "wall_sec": time.perf_counter() - t_start}


def summary_row(run_id: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    cost = rec["returned"]["cum"]
    return {
        "run_id": run_id, "domain": rec["domain"], "split": rec["split"], "task_id": rec["task_id"],
        "final_is_correct": bool(rec["returned"]["correct"]), "source": rec["returned"]["source"],
        "policy_action": (rec["policy"] or {}).get("action", ""), "policy_dp": (rec["policy"] or {}).get("dp", ""),
        "output_tokens": cost["out_tok"], "total_tokens": cost["in_tok"] + cost["out_tok"],
        "llm_calls": cost["calls"], "llm_sec": cost["llm_sec"], "wall_sec": rec["wall_sec"],
    }


def print_summary(rows: List[Dict[str, Any]], title: str) -> None:
    n = len(rows)
    if not n:
        print("No tasks were run.")
        return

    def mean(key: str) -> float:
        return sum(float(r[key]) for r in rows) / n

    print("=" * 60)
    print(title)
    print(f"Tasks: {n} | accuracy: {sum(1 for r in rows if r['final_is_correct']) / n:.2%}")
    print(f"Mean output tokens per task:           {mean('output_tokens'):.1f}")
    print(f"Mean total tokens per task:            {mean('total_tokens'):.1f}")
    print(f"Mean LLM calls per task:               {mean('llm_calls'):.2f}")
    print(f"Mean LLM seconds per task:             {mean('llm_sec'):.2f}")
    print(f"Mean wall-clock seconds per task:      {mean('wall_sec'):.2f}")
    print("=" * 60)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--domain", required=True, help="code | math | mcq_<subset> (mcq_physics, mcq_health, mcq_medqa, ...)")
    ap.add_argument("--split", default="test", help="train | test (code also has validation)")
    ap.add_argument("--limit", type=int, default=None, help="Number of tasks (default: all).")
    ap.add_argument("--visible_tests_k", type=int, default=1, help="Code only: tests the workflow may see.")
    ap.add_argument("--llm_api", default="ollama", help="ollama | fake (fake = canned replies, no GPU)")
    ap.add_argument("--model", default="qwen2.5-coder:14b")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--repair_mode", choices=["always", "on_fail"], default="always",
                    help="always = repair call after every check (the authors' workflow); on_fail = only when the check fails.")
    ap.add_argument("--equivalence", choices=["both_return", "strict", "visible"], default="both_return",
                    help="Code only: how two programs are judged 'the same answer' (see las_mbpp/skip/equivalence.py).")
    ap.add_argument("--eval_timeout_sec", type=float, default=60.0)
    ap.add_argument("--output_dir", default="results")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--resume", default=None, help="An interrupted run folder to continue (tasks already saved are skipped).")


def prepare_run(args: argparse.Namespace, kind: str) -> Dict[str, Any]:
    if args.seed is not None:
        os.environ["LAS_SEED"] = str(args.seed)
    else:
        os.environ.pop("LAS_SEED", None)
    if args.domain == "code":
        domain = get_domain("code", eval_timeout_sec=args.eval_timeout_sec, equivalence=args.equivalence)
    else:
        domain = get_domain(args.domain)
    tasks = domain.load_tasks(args.split, limit=args.limit, visible_k=args.visible_tests_k)
    for task in tasks:
        task.setdefault("split", args.split)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{args.run_name or kind + '_' + domain.name + '_' + args.split}"
    run_dir = Path(args.output_dir).resolve() / run_id
    if getattr(args, "resume", None):
        run_dir = Path(args.resume).resolve()
        run_id = run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({"run_id": run_id, "kind": kind, "domain_name": domain.name, "n_tasks": len(tasks),
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()})
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {"domain": domain, "tasks": tasks, "run_id": run_id, "run_dir": run_dir}


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect full-workflow traces with decision points.")
    add_common_args(ap)
    ap.add_argument("--branch_dps", default="first",
                    help=f"Decision points where the 'check and repair now' branch is also run. Comma-separated from {DP_NAMES}, or 'none'.")
    args = ap.parse_args()
    branch_dps = [] if args.branch_dps == "none" else [s.strip() for s in args.branch_dps.split(",") if s.strip()]

    run = prepare_run(args, "collect")
    domain, run_dir = run["domain"], run["run_dir"]
    rows: List[Dict[str, Any]] = []
    trace_path = run_dir / "traces.jsonl"
    if trace_path.exists():  # --resume: keep what is already there
        with trace_path.open("r", encoding="utf-8") as fh:
            rows = [summary_row(run["run_id"], json.loads(line)) for line in fh if line.strip()]
    done = {str(r["task_id"]) for r in rows}
    errors = 0
    t0 = time.perf_counter()
    with trace_path.open("a", encoding="utf-8") as fh:
        for i, task in enumerate(run["tasks"], 1):
            if str(task["task_id"]) in done:
                continue
            client = make_client(args.llm_api, domain, task, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
            try:
                rec = run_workflow(domain=domain, task=task, client=client, model=args.model,
                                   repair_mode=args.repair_mode, branch_dps=branch_dps)
            except Exception as exc:  # noqa: BLE001 - one bad task must not end a long run
                errors += 1
                print(f"[TASK ERROR] task_id={task['task_id']} {type(exc).__name__}: {exc}", flush=True)
                continue
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            rows.append(summary_row(run["run_id"], rec))
            if rows and (i % 10 == 0 or i == len(run["tasks"])):
                acc = sum(1 for r in rows if r["final_is_correct"]) / len(rows)
                print(f"[{i}/{len(run['tasks'])}] accuracy so far {acc:.2%} | {time.perf_counter() - t0:.0f}s", flush=True)

    import pandas as pd

    pd.DataFrame(rows).to_csv(run_dir / "summary.csv", index=False)
    print_summary(rows, f"FULL WORKFLOW (collect) | domain={domain.name} split={args.split} seed={args.seed}")
    print(f"Traces: {trace_path}" + (f" | tasks skipped after an error: {errors}" if errors else ""))


if __name__ == "__main__":
    main()