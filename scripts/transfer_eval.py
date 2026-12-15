#!/usr/bin/env python3
"""Main results table and ablation table, with NO peeking at the tested domain. CPU only.

For each tested domain:
  1. train the stop controller on the training traces of the OTHER domains only
  2. choose its threshold on those same source traces (never on the tested domain)
  3. apply every policy to the tested domain's TEST traces
  4. compare with the full workflow, using paired tests on the same tasks

  python scripts/transfer_eval.py --train results/<code_train> results/<math_train> \
                                  --test  results/<code_test>  results/<math_test> results/<humaneval_test> \
                                  --select accuracy --ablation
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import replay  # noqa: E402
from las_mbpp.cli.train_scorer import domain_weights, fit, predict  # noqa: E402
from las_mbpp.skip.features import DP_NAMES, GROUPS, feature_names  # noqa: E402
from las_mbpp.skip.policy import choose_action, simple_rule  # noqa: E402
from las_mbpp.skip.scorer import ChangeScorer  # noqa: E402
from las_mbpp.skip.traces import load_records, to_frame  # noqa: E402
from las_mbpp.skip.vetoes import VETOES  # noqa: E402

Choose = Callable[[Dict[str, Any]], str]
hand_rule = simple_rule  # older name, kept for other scripts


def mcnemar(a: List[bool], b: List[bool]) -> float:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n)


def controller(scorer: ChangeScorer, tau: Optional[float], vetoes: List[str]) -> Choose:
    return lambda dp: choose_action(dp, scorer.predict(dp["features"]), tau, vetoes=vetoes, allow_repair=True, allowed=DP_NAMES)


def hybrid(scorer: ChangeScorer, tau: Optional[float], vetoes: List[str]) -> Choose:
    """The simple rule decides first. Where it says 'continue' AFTER the first agent, the learned controller may stop."""
    ctrl = controller(scorer, tau, vetoes)

    def choose(dp: Dict[str, Any]) -> str:
        action = simple_rule(dp)
        if action != "continue" or dp["name"] == "first" or tau is None:
            return action
        return ctrl(dp)

    return choose


def train_controller(src: Any, src_recs: List[Dict[str, Any]], groups: List[str], vetoes: List[str],
                     args: argparse.Namespace) -> Tuple[Optional[ChangeScorer], Optional[float], Optional[float]]:
    """Fit the scorer on the source traces and pick its thresholds there. Returns (scorer, threshold, hybrid threshold)."""
    names = feature_names(groups)
    cols = [f"f_{n}" for n in names]
    if src.empty or len(np.unique(src["y"])) < 2:
        return None, None, None
    x, y = src[cols].to_numpy(dtype=float), src["y"].to_numpy(dtype=int)
    params = fit(x, y, domain_weights(src["domain"]), "logistic", args.C)
    grid = sorted(set(np.round(np.quantile(predict(params, x), np.linspace(0.02, 0.98, args.grid_size)), 6).tolist()))
    scorer = ChangeScorer(feature_names=names, mean=params["mean"], std=params["std"], coef=params["coef"],
                          intercept=params["intercept"], threshold_grid=grid)
    parts = [[r for r in src_recs if r["domain"] == dom] for dom in sorted(src["domain"].unique())]
    rule_acc = [replay.evaluate(part, simple_rule, DP_NAMES)["accuracy"] for part in parts]
    tau: Optional[float] = None
    tau_h: Optional[float] = None
    for cand in grid:  # thresholds are increasing, so the last one that passes is the cheapest
        ms = [replay.evaluate(part, controller(scorer, cand, vetoes), DP_NAMES) for part in parts]
        if all((m["changed_in_exits"] <= 100 * args.alpha) if args.select == "change" else (m["vs_full"] >= 0.0) for m in ms):
            tau = cand
        hs = [replay.evaluate(part, hybrid(scorer, cand, vetoes), DP_NAMES)["accuracy"] for part in parts]
        if all(h >= base for h, base in zip(hs, rule_acc)):
            tau_h = cand
    return scorer, tau, tau_h


def show(title: str, policies: Dict[str, Choose], target: List[Dict[str, Any]]) -> None:
    full_correct = [bool(r["full"]["correct"]) for r in target]
    print(f"   {title}")
    print(f"   {'policy':<50}{'accuracy':>9}{'vs full':>9}{'p':>7}{'tokens':>9}{'saved':>8}{'calls':>7}{'sec':>7}{'differs':>9}")
    for name, choose in policies.items():
        outs = [replay.run_policy(r, choose, DP_NAMES) for r in target]
        m = replay.evaluate(target, choose, DP_NAMES)
        p = mcnemar([bool(o["correct"]) for o in outs], full_correct)
        differs = 100 * sum(1 for o in outs if o["early"] and not o["same"]) / len(outs)
        print(f"   {name:<50}{m['accuracy']:>8.2f}%{m['vs_full']:>+9.2f}{p:>7.2f}{m['tokens']:>9.0f}{m['tokens_saved']:>7.1f}%"
              f"{m['calls']:>7.2f}{m['llm_sec']:>7.1f}{differs:>8.1f}%")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Main table and ablation table, without peeking at the tested domain.")
    ap.add_argument("--train", nargs="+", required=True, help="Training-split collect runs (domains that have one).")
    ap.add_argument("--test", nargs="+", required=True, help="Test-split collect runs, all domains.")
    ap.add_argument("--select", choices=["change", "accuracy"], default="accuracy",
                    help="How the controller's threshold is chosen on the SOURCE domains. accuracy: cheapest threshold whose "
                         "source accuracy is at least the full workflow's (uses gold labels of the source domains). "
                         "change: largest threshold whose early stops differ from the full workflow at most --alpha of the time.")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--pooled", action="store_true",
                    help="Train ONE controller on the training traces of ALL domains (the tested domain included).")
    ap.add_argument("--ablation", action="store_true", help="Also print the ablation table for every domain.")
    ap.add_argument("--feature_groups", default=",".join(GROUPS))
    ap.add_argument("--vetoes", default=",".join(VETOES))
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--grid_size", type=int, default=40)
    args = ap.parse_args()

    groups = [g.strip() for g in args.feature_groups.split(",") if g.strip()]
    vetoes = [] if args.vetoes == "none" else [s.strip() for s in args.vetoes.split(",") if s.strip()]
    train_recs, test_recs = load_records(args.train), load_records(args.test)
    frame = to_frame(train_recs, "change")
    print(f"Controller threshold chosen on source domains by: {args.select}" + (f" (alpha = {args.alpha})" if args.select == "change" else ""))
    print("p = exact McNemar test on the same tasks, against the full workflow. accuracy, saved and differs are in %.\n")

    for held in sorted({r["domain"] for r in test_recs}):
        src = frame if args.pooled else frame[frame["domain"] != held]
        src_recs = train_recs if args.pooled else [r for r in train_recs if r["domain"] != held]
        target = [r for r in test_recs if r["domain"] == held]
        src_domains = sorted(src["domain"].unique()) if not src.empty else []
        scorer, tau, tau_h = train_controller(src, src_recs, groups, vetoes, args)
        has_check = any(dp["features"].get("has_check", 0.0) > 0 for r in target for dp in r["dps"])
        has_vote = any("vote" in dp for r in target for dp in r["dps"])
        n_vote = sum(1 for r in target if any("vote" in dp for dp in r["dps"]))

        print(f"== {held}  ({len(target)} test tasks) | controller trained on {src_domains} | threshold = {tau} | hybrid threshold = {tau_h}")
        main_rows: Dict[str, Choose] = {
            "full workflow": lambda dp: "continue",
            "first agent only": lambda dp: "exit" if dp["name"] == "first" else "continue",
            "simple rule": simple_rule,
        }
        if scorer is not None:
            main_rows["learned controller"] = controller(scorer, tau, vetoes)
            main_rows["simple rule + controller after first agent"] = hybrid(scorer, tau_h, vetoes)
        show("MAIN TABLE", main_rows, target)

        if not args.ablation:
            continue
        abl: Dict[str, Choose] = {"simple rule (reference)": simple_rule}
        if has_check:
            abl["rule: always repair after the first agent"] = lambda dp: "repair" if dp["name"] == "first" else "continue"
            abl["rule: stop when the check passes, at any point"] = (
                lambda dp: "exit" if dp["features"].get("check_all_pass", 0.0) >= 1.0 else "continue")
        abl["rule: agreement only (no check, no repair, no vote)"] = (
            lambda dp: "exit" if dp["features"].get("unanimous", 0.0) >= 1.0 else "continue")
        if has_vote:
            abl[f"rule: without the vote ({n_vote} tasks run in full)"] = replay.rule_without_vote
        if scorer is not None:
            abl["learned controller (reference)"] = controller(scorer, tau, vetoes)
            if vetoes:
                s2, t2, _ = train_controller(src, src_recs, groups, [], args)
                abl["controller: no hard rules"] = controller(s2, t2, [])
            for g in groups:
                rest = [x for x in groups if x != g]
                if not rest:
                    continue
                s3, t3, _ = train_controller(src, src_recs, rest, vetoes, args)
                if s3 is not None:
                    abl[f"controller: without {g} signals"] = controller(s3, t3, vetoes)
        show("ABLATION TABLE", abl, target)

    print("'differs' = share of ALL tasks whose returned answer is not the full workflow's answer.")
    print("If threshold = None, no threshold met the rule on the source domains, so the controller runs the full workflow.")


if __name__ == "__main__":
    main()
