#!/usr/bin/env python3
"""Deploy the stop controller on a stream of tasks, with random audits and online certification.

Until a threshold is certified the full workflow runs on every task. After that the controller stops early
where it can, and a random fraction of those early stops is audited by also running the full workflow.

  python -m las_mbpp.workflows.skip_deploy --domain code --split test --scorer artifacts/skip/scorer.json --run_name deploy_code
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from las_mbpp.skip.certifier import ExitCertifier
from las_mbpp.skip.features import DP_NAMES
from las_mbpp.skip.policy import COST_KEYS, REPAIR_DP, choose_action, outcome, simple_rule
from las_mbpp.skip.scorer import load_scorer
from las_mbpp.skip.vetoes import VETOES
from las_mbpp.workflows.skip_workflow import add_common_args, make_client, prepare_run, print_summary, run_workflow, summary_row


def branch_extra(rec: Dict[str, Any]) -> Dict[str, float]:
    """Cost of the 'check and repair after the first agent' call that a full run makes only to learn its outcome."""
    zero = {k: 0.0 for k in COST_KEYS}
    dps = rec["dps"]
    if rec["full"] is None or not dps or "repair" not in dps[0]:
        return zero
    policy = rec["policy"]
    if policy is not None and policy["action"] == "repair" and policy["dp_index"] == 0:
        return zero  # already charged to the controller's own path
    if dps[0]["answer"] == dps[-1]["answer"]:
        return zero  # same call as the workflow's own final repair
    return dps[0]["repair"]["extra"]


def gate_rule(dp: Dict[str, Any]) -> str:  # LIVE_POLICIES_PATCH
    """Our gates. With a test: stop at the first answer that passes it. Math: stop when the three agents agree, else a program check."""
    f = dp["features"]
    if f.get("has_check", 0.0) >= 1.0:
        return "exit" if f.get("check_all_pass", 0.0) >= 1.0 else "continue"
    if dp.get("can_vote"):
        return simple_rule(dp)
    if dp["name"] != "debate_initial":
        return "continue"
    return "exit" if f.get("unanimous", 0.0) >= 1.0 else "program"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the stop controller online, with audits and certification.")
    add_common_args(ap)
    ap.add_argument("--policy", choices=["controller", "rule", "first", "frozen", "hybrid", "gate"], default="controller",
                    help="controller = learned scorer + threshold (needs --scorer); rule = the training-free rule (no scorer, no audits).")
    ap.add_argument("--scorer", type=Path, default=None)
    ap.add_argument("--alpha", type=float, default=0.05, help="Allowed rate of changed answers among early stops.")
    ap.add_argument("--delta", type=float, default=0.05, help="Allowed chance that a bad threshold is ever certified.")
    ap.add_argument("--audit_prob", type=float, default=0.2, help="Share of early stops that are also run in full.")
    ap.add_argument("--bet_frac", type=float, default=0.5)
    ap.add_argument("--fixed_tau", type=float, default=None, help="Skip certification and use this threshold from the start (no audits).")
    ap.add_argument("--vetoes", default=",".join(VETOES), help=f"Hard rules, from {list(VETOES)}, or 'none'.")
    ap.add_argument("--actions", choices=["exit", "exit+repair"], default="exit+repair")
    ap.add_argument("--decision_points", default="all", help=f"'all' or comma-separated from {DP_NAMES}.")
    ap.add_argument("--stream_seed", type=int, default=0, help="Order of the task stream and the audit coin.")
    args = ap.parse_args()
    use_rule = args.policy in ("rule", "first", "gate")  # no scorer, no certification, no audits
    if use_rule:
        args.fixed_tau = 0.0
    elif args.scorer is None:
        ap.error("--scorer is required for the policies controller, frozen and hybrid")
    saved_vetoes = None
    if args.policy in ("frozen", "hybrid"):  # the saved threshold and hard rules of a frozen controller; nothing is fitted
        meta = load_scorer(args.scorer).meta
        if meta.get("threshold") is None:
            ap.error(f"{args.scorer} has no saved threshold")
        args.fixed_tau, saved_vetoes = float(meta["threshold"]), list(meta.get("vetoes", list(VETOES)))

    run = prepare_run(args, "deploy")
    domain, run_dir, tasks = run["domain"], run["run_dir"], list(run["tasks"])
    random.Random(args.stream_seed).shuffle(tasks)
    coin = random.Random(args.stream_seed + 1)
    scorer = None if use_rule else load_scorer(args.scorer)
    rule = {
        "vetoes": saved_vetoes if saved_vetoes is not None else ([] if args.vetoes == "none" else [s.strip() for s in args.vetoes.split(",") if s.strip()]),
        "allow_repair": args.actions == "exit+repair",
        "allowed": DP_NAMES if args.decision_points == "all" else [s.strip() for s in args.decision_points.split(",")],
    }
    cert: Optional[ExitCertifier] = None
    if args.fixed_tau is None:
        cert = ExitCertifier(scorer.threshold_grid, alpha=args.alpha, delta=args.delta, audit_prob=args.audit_prob,
                             bet_frac=args.bet_frac, state_path=run_dir / "certifier_state.json")
    branch_dps = (REPAIR_DP,) if rule["allow_repair"] and cert is not None else ()  # only certification needs that branch

    rows: List[Dict[str, Any]] = []
    first_certified_at: Optional[int] = None
    audited_early = audited_changed = 0
    t0 = time.perf_counter()
    with (run_dir / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for i, task in enumerate(tasks, 1):
            tau = args.fixed_tau if cert is None else cert.deployed()
            audit = cert is not None and coin.random() < args.audit_prob

            def decide(dp: Dict[str, Any], tau: Optional[float] = tau) -> str:
                if args.policy == "rule":
                    return simple_rule(dp)
                if args.policy == "first":
                    return "exit" if dp["name"] == "first" else "continue"
                if args.policy == "gate":
                    return gate_rule(dp)
                dp["score"] = scorer.predict(dp["features"])
                action = choose_action(dp, dp["score"], tau, **rule)
                if args.policy == "hybrid":  # the simple rule decides first; after the first agent the controller may stop
                    ruled = simple_rule(dp)
                    return ruled if (ruled != "continue" or dp["name"] == "first") else action
                return action

            client = make_client(args.llm_api, domain, task, max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed)
            try:
                rec = run_workflow(domain=domain, task=task, client=client, model=args.model, repair_mode=args.repair_mode,
                                   branch_dps=branch_dps, decide=decide if tau is not None else None,
                                   force_full=audit or tau is None)
            except Exception as exc:  # noqa: BLE001
                print(f"[TASK ERROR] task_id={task['task_id']} {type(exc).__name__}: {exc}", flush=True)
                continue

            early = rec["policy"] is not None
            observed = rec["full"] is not None
            if observed and cert is not None:
                scores = [dp.get("score", scorer.predict(dp["features"])) for dp in rec["dps"]]
                outs = [outcome(rec["dps"], scores, g, **rule) for g in cert.grid]
                cert.update([None if o is None else o["changed"] for o in outs], deployed_tau=tau, deployed_early=early)
                if first_certified_at is None and cert.deployed() is not None:
                    first_certified_at = i
            if observed and early:
                audited_early += 1
                audited_changed += int(not rec["policy"]["same_as_final"])

            row = summary_row(run["run_id"], rec)
            extra = branch_extra(rec)
            row["output_tokens"] += extra["out_tok"]
            row["total_tokens"] += extra["in_tok"] + extra["out_tok"]
            row["llm_calls"] += extra["calls"]
            row["llm_sec"] += extra["llm_sec"]
            row.update({"tau": tau, "stopped_early": early, "full_observed": observed, "audited": bool(early and observed)})
            rows.append(row)
            rec["deploy"] = {"tau": tau, "audit_coin": audit}
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(tasks):
                acc = sum(1 for r in rows if r["final_is_correct"]) / len(rows)
                print(f"[{i}/{len(tasks)}] accuracy {acc:.2%} | threshold in use: {tau} | {time.perf_counter() - t0:.0f}s", flush=True)

    import pandas as pd

    pd.DataFrame(rows).to_csv(run_dir / "summary.csv", index=False)
    print_summary(rows, f"STOP CONTROLLER (deploy) | domain={domain.name} split={args.split} seed={args.seed}")
    n = max(1, len(rows))
    stops = sum(1 for r in rows if r["stopped_early"] and not r["full_observed"])
    print(f"Early stops returned to the user: {stops} of {len(rows)} ({stops / n:.1%})")
    print(f"Audited early stops: {audited_early} | of those, answer differed from the full workflow: {audited_changed}")
    if cert is None:
        counts: Dict[str, int] = {}
        for r in rows:
            key = r["policy_action"] or "full workflow"
            counts[key] = counts.get(key, 0) + 1
        print(f"Policy: {args.policy} (no certification, no audits)" + ("" if use_rule else f" | threshold {args.fixed_tau}"))
        print("How tasks ended: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    elif cert is None:
        print(f"Fixed threshold {args.fixed_tau} (no certification, no audits)")
    else:
        when = "never" if first_certified_at is None else f"after {first_certified_at} tasks"
        print(f"Certified threshold at the end: {cert.deployed()} | first certification: {when} | drift resets: {cert.resets}")
        print(f"Guarantee if certified: changed answers among early stops < {args.alpha:.0%}, with confidence {1 - args.delta:.0%}")
    print(f"Traces: {run_dir / 'traces.jsonl'}")


if __name__ == "__main__":
    main()
