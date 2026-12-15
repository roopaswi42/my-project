#!/usr/bin/env python3
"""Simulate deployment with audits and certification on saved full-workflow traces. CPU only.

The saved test traces are replayed as a stream in many random orders. Three ways to set the threshold:
  online  : start with the full workflow, certify thresholds from audits while running (the proposed method)
  offline : run the first --n_cal tasks in full, pick the threshold once from them, then no audits
  fixed   : use --tau from the start, no audits and no guarantee

  python scripts/replay_certify.py --traces results/<collect_test_run> --scorer artifacts/skip/scorer.json
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from las_mbpp.skip.certifier import ExitCertifier  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import COST_KEYS, outcome  # noqa: E402
from las_mbpp.skip.scorer import load_scorer  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.skip.vetoes import VETOES  # noqa: E402


def tokens(cost: Dict[str, float]) -> float:
    return cost["in_tok"] + cost["out_tok"]


def prepare(records: List[Dict[str, Any]], scorer: Any, grid: List[float], rule: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per task: the full-workflow result, and what the controller would do at every grid threshold."""
    items = []
    for rec in records:
        dps = rec["dps"]
        scores = [scorer.predict(dp["features"]) for dp in dps]
        full_cost = dict(rec["full"]["cum"])
        if rule["allow_repair"] and dps and "repair" in dps[0] and dps[0]["answer"] != dps[-1]["answer"]:
            # a fully observed task also pays for the 'repair after the first agent' call, to learn its outcome
            full_cost = {k: full_cost[k] + dps[0]["repair"]["extra"][k] for k in COST_KEYS}
        items.append({"full_correct": bool(rec["full"]["correct"]), "full_cost": rec["full"]["cum"],
                      "observed_cost": full_cost, "outs": [outcome(dps, scores, g, **rule) for g in grid]})
    return items


def upper_bound(k: int, n: int, level: float) -> float:
    """Exact (Clopper-Pearson) upper confidence bound for a rate, from k events in n trials."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - level, k + 1, n - k))


def simulate(items: List[Dict[str, Any]], grid: List[float], args: argparse.Namespace, audit_prob: float, order_seed: int) -> Dict[str, Any]:
    rng = random.Random(order_seed)
    stream = list(items)
    rng.shuffle(stream)
    cert = ExitCertifier(grid, alpha=args.alpha, delta=args.delta, audit_prob=audit_prob, bet_frac=args.bet_frac) if args.mode == "online" else None
    j_fixed: Optional[int] = None
    if args.mode == "fixed":
        j_fixed = min(range(len(grid)), key=lambda j: abs(grid[j] - args.tau))
    correct = tok = sec = 0.0
    stops = audits = changed = 0
    first_cert: Optional[int] = None
    for i, item in enumerate(stream, 1):
        if args.mode == "online":
            tau = cert.deployed()
            j = None if tau is None else grid.index(tau)
        elif args.mode == "offline":
            if i <= args.n_cal:
                j = None
            else:
                if i == args.n_cal + 1:  # choose once, from the calibration tasks, with a union bound over thresholds
                    cal = stream[: args.n_cal]
                    ok = []
                    for jj in range(len(grid)):
                        outs = [c["outs"][jj] for c in cal if c["outs"][jj] is not None]
                        if upper_bound(sum(o["changed"] for o in outs), len(outs), args.delta / len(grid)) <= args.alpha:
                            ok.append(jj)
                    j_fixed = max(ok) if ok else None
                    first_cert = i if j_fixed is not None else None
                j = j_fixed
        else:
            j = j_fixed
        out = None if j is None else item["outs"][j]
        audit = args.mode == "online" and rng.random() < audit_prob
        observed = out is None or audit
        if observed:
            correct += item["full_correct"]
            cost = item["observed_cost"] if (args.mode == "online" or (args.mode == "offline" and i <= args.n_cal)) else item["full_cost"]
            if cert is not None:
                cert.update([None if o is None else o["changed"] for o in item["outs"]],
                            deployed_tau=None if j is None else grid[j], deployed_early=out is not None)
                if first_cert is None and cert.deployed() is not None:
                    first_cert = i
            audits += int(out is not None)
        else:
            correct += out["correct"]
            cost = out["cost"]
            stops += 1
            changed += int(out["changed"])
        tok += tokens(cost)
        sec += cost["llm_sec"]
    n = len(stream)
    if args.mode == "online":
        final_tau = cert.deployed()
        j_final = None if final_tau is None else grid.index(final_tau)
    else:
        j_final = j_fixed
    true_risk = None
    if j_final is not None:
        outs = [it["outs"][j_final] for it in items if it["outs"][j_final] is not None]
        true_risk = sum(o["changed"] for o in outs) / len(outs) if outs else 0.0
    return {"accuracy": 100 * correct / n, "tokens": tok / n, "llm_sec": sec / n, "stop_rate": 100 * stops / n,
            "audit_rate": 100 * audits / n, "changed_in_stops": 100 * changed / stops if stops else 0.0,
            "first_cert": first_cert, "certified": j_final is not None,
            "final_tau": None if j_final is None else grid[j_final],
            "violation": bool(true_risk is not None and true_risk > args.alpha)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate audits and certification on saved traces.")
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--scorer", type=Path, required=True)
    ap.add_argument("--mode", choices=["online", "offline", "fixed"], default="online")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--audit_probs", default="0.1,0.2,0.5", help="Comma-separated audit rates to compare (online mode).")
    ap.add_argument("--bet_frac", type=float, default=0.5)
    ap.add_argument("--n_cal", type=int, default=100, help="offline mode: tasks run in full to choose the threshold.")
    ap.add_argument("--tau", type=float, default=0.5, help="fixed mode: the threshold.")
    ap.add_argument("--n_orders", type=int, default=200, help="Random stream orders to average over.")
    ap.add_argument("--vetoes", default=",".join(VETOES))
    ap.add_argument("--actions", choices=["exit", "exit+repair"], default="exit+repair")
    ap.add_argument("--decision_points", default="all")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scorer = load_scorer(args.scorer)
    grid = list(scorer.threshold_grid)
    rule = {
        "vetoes": [] if args.vetoes == "none" else [s.strip() for s in args.vetoes.split(",") if s.strip()],
        "allow_repair": args.actions == "exit+repair",
        "allowed": DP_NAMES if args.decision_points == "all" else [s.strip() for s in args.decision_points.split(",")],
    }
    records = load_records(args.traces)
    audit_probs = [float(p) for p in args.audit_probs.split(",")] if args.mode == "online" else [0.0]
    rows = []
    for domain in sorted({r["domain"] for r in records}):
        items = prepare([r for r in records if r["domain"] == domain], scorer, grid, rule)
        n = len(items)
        full_acc = 100 * sum(it["full_correct"] for it in items) / n
        full_tok = sum(tokens(it["full_cost"]) for it in items) / n
        full_sec = sum(it["full_cost"]["llm_sec"] for it in items) / n
        for p in audit_probs:
            sims = [simulate(items, grid, args, p if p > 0 else 0.2, args.seed + k) for k in range(args.n_orders)]
            certs = [s["first_cert"] for s in sims if s["first_cert"] is not None]
            rows.append({
                "domain": domain, "n": n, "mode": args.mode, "audit_prob": p if args.mode == "online" else "",
                "accuracy": statistics.mean(s["accuracy"] for s in sims),
                "vs_full": statistics.mean(s["accuracy"] for s in sims) - full_acc,
                "tokens_saved": 100 * (1 - statistics.mean(s["tokens"] for s in sims) / full_tok) if full_tok else 0.0,
                "time_saved": 100 * (1 - statistics.mean(s["llm_sec"] for s in sims) / full_sec) if full_sec else 0.0,
                "stop_rate": statistics.mean(s["stop_rate"] for s in sims),
                "audit_rate": statistics.mean(s["audit_rate"] for s in sims),
                "changed_in_stops": statistics.mean(s["changed_in_stops"] for s in sims),
                "certified_runs": 100 * sum(s["certified"] for s in sims) / len(sims),
                "tasks_to_certify": statistics.median(certs) if certs else float("nan"),
                "bad_threshold_runs": 100 * sum(s["violation"] for s in sims) / len(sims),
            })
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"mode={args.mode} | alpha={args.alpha} delta={args.delta} | {args.n_orders} random stream orders | actions={args.actions}")
    print("All columns except tasks_to_certify are in %. bad_threshold_runs should stay at or below delta.\n")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()