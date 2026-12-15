#!/usr/bin/env python3
"""One controller for every NEW benchmark: train once on a mix of benchmarks, freeze the weights and ONE threshold. CPU only.

  fit  : python scripts/frozen_controller.py fit  --traces <collect runs of the source benchmarks> --out artifacts/skip/frozen.json
  test : python scripts/frozen_controller.py test --scorer artifacts/skip/frozen.json --traces <collect runs of a new benchmark>

fit  trains the scorer on all given runs together and picks ONE threshold: the cheapest one that loses at most
     --tolerance accuracy points against the reference (simple rule or full workflow) on EVERY source benchmark.
test changes nothing: it applies the saved weights and the saved threshold to benchmarks the controller never saw.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import replay  # noqa: E402
import transfer_eval as te  # noqa: E402
import numpy as np  # noqa: E402
from adapt_eval import controller, train_scorer  # noqa: E402
from ladder import escalate  # noqa: E402  THREE_RULES_PATCH
from las_mbpp.cli.train_scorer import domain_weights, predict  # noqa: E402
from las_mbpp.cli.train_scorer import fit as fit_model  # noqa: E402
from las_mbpp.skip.features import ALL_FEATURES  # noqa: E402
from las_mbpp.skip.scorer import ChangeScorer  # noqa: E402
from las_mbpp.skip.traces import to_frame  # noqa: E402
from las_mbpp.skip.features import DP_NAMES  # noqa: E402
from las_mbpp.skip.policy import simple_rule  # noqa: E402
from las_mbpp.skip.scorer import load_scorer  # noqa: E402
from las_mbpp.skip.traces import load_records  # noqa: E402
from las_mbpp.skip.vetoes import VETOES  # noqa: E402


def by_domain(recs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    return {d: [r for r in recs if r["domain"] == d] for d in sorted({r["domain"] for r in recs})}


def train_subset(recs: List[Dict[str, Any]], c: float, grid_size: int, names: List[str]) -> ChangeScorer:
    """The same training as usual, but with only the named signals as inputs."""
    unknown = [n for n in names if n not in ALL_FEATURES]
    if unknown:
        sys.exit(f"Unknown signals {unknown}. Choose from {ALL_FEATURES}.")
    frame = to_frame(recs, "change")
    x, y = frame[[f"f_{n}" for n in names]].to_numpy(dtype=float), frame["y"].to_numpy(dtype=int)
    params = fit_model(x, y, domain_weights(frame["domain"]), "logistic", c)
    grid = sorted(set(np.round(np.quantile(predict(params, x), np.linspace(0.02, 0.98, grid_size)), 6).tolist()))
    return ChangeScorer(feature_names=names, mean=params["mean"], std=params["std"], coef=params["coef"],
                        intercept=params["intercept"], threshold_grid=grid)


def fit(args: argparse.Namespace) -> None:
    recs = load_records(args.traces)
    parts = by_domain(recs)
    scorer = train_subset(recs, args.C, args.grid_size, args.signals) if args.signals else train_scorer(recs, args.C, args.grid_size)
    if scorer is None:
        sys.exit("No usable traces to train on.")
    vetoes = [] if args.vetoes == "none" else list(VETOES)
    ref = simple_rule if args.reference == "rule" else (lambda dp: "continue")
    base = {d: replay.evaluate(p, ref, DP_NAMES)["accuracy"] for d, p in parts.items()}
    full = {d: replay.evaluate(p, lambda dp: "continue", DP_NAMES) for d, p in parts.items()}
    rule = {d: replay.evaluate(p, simple_rule, DP_NAMES) for d, p in parts.items()}
    tau: Optional[float] = None
    rows = []
    for cand in scorer.threshold_grid:  # increasing: the last one that passes stops most often
        ms = {d: replay.evaluate(p, controller(scorer, cand, vetoes), DP_NAMES) for d, p in parts.items()}
        ok = all(ms[d]["accuracy"] >= base[d] - args.tolerance for d in parts)
        tau = cand if ok else tau
        rows.append((cand, ok, ms))
    scorer.meta = {"threshold": tau, "sources": {d: len(p) for d, p in parts.items()}, "reference": args.reference, "tolerance": args.tolerance, "vetoes": vetoes}
    scorer.save(args.out)
    print(f"Trained on {scorer.meta['sources']} | rule: at most {args.tolerance} points below the {args.reference} on every source")
    print(f"ONE threshold = {tau} | hard rules: {vetoes or 'none (learned weights only)'} | saved: {args.out}")
    if tau is None:
        print("No threshold met the rule. Raise --tolerance, or use --reference full.")
    head = "".join(f"{d + ' acc':>16}{'tokens':>8}" for d in parts)
    print(f"   {'threshold':<22}{head}")
    line = lambda name, ms: print(f"   {name:<22}" + "".join(f"{ms[d]['accuracy']:>15.2f}%{ms[d]['tokens']:>8.0f}" for d in parts))  # noqa: E731
    line("full workflow", full)
    line("simple rule", rule)
    step = max(1, len(rows) // 8)
    for i, (cand, ok, ms) in enumerate(rows):
        if i % step == 0 or cand == tau or i == len(rows) - 1:
            line(f"{cand:.4f} {'ok' if ok else '  '}{' <- chosen' if cand == tau else ''}", ms)
    print(f"   ALL WEIGHTS (negative = safer to stop, positive = keep going) | intercept {scorer.intercept:+.3f}")
    for n, w in sorted(zip(scorer.feature_names, scorer.coef), key=lambda kv: -abs(kv[1])):
        print(f"      {n:<20}{w:>+8.3f}")


def three_plus(scorer: ChangeScorer, tau: Optional[float], vetoes: List[str]):
    """The three rules decide first. Where they say 'continue' AFTER the first agent, the frozen controller may stop."""
    ctrl = controller(scorer, tau, vetoes)

    def choose(dp: Dict[str, Any]) -> str:
        action = escalate(dp)
        return action if (action != "continue" or dp["name"] == "first" or tau is None) else ctrl(dp)

    return choose


def test(args: argparse.Namespace) -> None:
    scorer = load_scorer(args.scorer)
    tau = scorer.meta.get("threshold") if args.threshold is None else args.threshold
    vetoes = scorer.meta.get("vetoes", list(VETOES))
    print(f"Frozen controller: {args.scorer} | trained on {scorer.meta.get('sources')} | threshold = {tau} | hard rules: {vetoes or 'none'} | nothing is fitted here")
    print("p = exact McNemar test on the same tasks, against the full workflow.\n")
    for d, target in by_domain(load_records(args.traces)).items():
        print(f"== {d}  ({len(target)} tasks, never seen in training)")
        te.show("FROZEN CONTROLLER ON A NEW BENCHMARK", {
            "full workflow": lambda dp: "continue",
            "first agent only": lambda dp: "exit" if dp["name"] == "first" else "continue",
            "simple rule": simple_rule,
            "frozen controller": controller(scorer, tau, vetoes),
            "simple rule + frozen controller after first agent": te.hybrid(scorer, tau, vetoes),
            "three rules": escalate,
            "three rules + frozen controller after first agent": three_plus(scorer, tau, vetoes),
        }, target)
        if not any(r["dps"][0]["features"].get("has_check", 0.0) >= 1.0 for r in target):
            print("   NOTE: on math, saved runs have no program call, so 'three rules' here = agree, else majority after round 1.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train once, freeze, and test on new benchmarks.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--traces", nargs="+", required=True)
    f.add_argument("--out", type=Path, default=Path("artifacts/skip/frozen.json"))
    f.add_argument("--reference", choices=["rule", "full"], default="rule", help="What the controller must not fall below on the source benchmarks.")
    f.add_argument("--tolerance", type=float, default=1.0, help="Accuracy points it may lose against the reference on each source benchmark.")
    f.add_argument("--vetoes", choices=["all", "none"], default="all", help="none = no hard rules: the learned weights decide alone (stop or continue).")
    f.add_argument("--signals", nargs="*", default=None, help="Train with only these signals (default: all 25).")
    f.add_argument("--C", type=float, default=1.0)
    f.add_argument("--grid_size", type=int, default=40)
    t = sub.add_parser("test")
    t.add_argument("--scorer", type=Path, default=Path("artifacts/skip/frozen.json"))
    t.add_argument("--traces", nargs="+", required=True)
    t.add_argument("--threshold", type=float, default=None, help="Only for a sensitivity check: use this threshold instead of the saved one.")
    args = ap.parse_args()
    fit(args) if args.cmd == "fit" else test(args)


if __name__ == "__main__":
    main()
