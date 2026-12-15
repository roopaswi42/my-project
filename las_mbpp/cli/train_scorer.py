#!/usr/bin/env python3
"""Train the stop controller from collect traces and report how well it transfers.

  python -m las_mbpp.cli.train_scorer --traces results/<collect_run> [more runs ...] --out artifacts/skip/scorer.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from las_mbpp.skip.features import DP_NAMES, GROUPS, feature_names
from las_mbpp.skip.scorer import ChangeScorer, TreeScorer
from las_mbpp.skip.traces import LABELS, load_records, to_frame


def domain_weights(domains: pd.Series) -> np.ndarray:
    """Every domain counts equally, however many rows it has."""
    counts = domains.value_counts()
    return (len(domains) / (len(counts) * domains.map(counts))).to_numpy(dtype=float)


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, model_type: str, c: float) -> Dict[str, Any]:
    if model_type == "gbt":
        model = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
        model.fit(x, y, sample_weight=w)
        return {"model": model}
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    model = LogisticRegression(C=c, max_iter=5000)
    model.fit((x - mean) / std, y, sample_weight=w)
    return {"mean": mean, "std": std, "coef": model.coef_[0], "intercept": float(model.intercept_[0])}


def predict(params: Dict[str, Any], x: np.ndarray) -> np.ndarray:
    if "model" in params:
        return params["model"].predict_proba(x)[:, 1]
    z = ((x - params["mean"]) / params["std"]) @ params["coef"] + params["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the label-free stop controller.")
    ap.add_argument("--traces", nargs="+", required=True, help="Collect run folders (or traces.jsonl files) to train on.")
    ap.add_argument("--test_traces", nargs="*", default=[], help="Optional held-out runs to score (for example an unseen domain).")
    ap.add_argument("--train_domains", default="", help="Comma-separated domains to keep from --traces (default: all).")
    ap.add_argument("--feature_groups", default=",".join(GROUPS), help=f"Comma-separated from {list(GROUPS)}.")
    ap.add_argument("--label", choices=sorted(LABELS), default="change")
    ap.add_argument("--model_type", choices=["logistic", "gbt"], default="logistic")
    ap.add_argument("--C", type=float, default=1.0, help="Inverse L2 strength (logistic only).")
    ap.add_argument("--grid_size", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("artifacts/skip/scorer.json"))
    args = ap.parse_args()

    groups = [g.strip() for g in args.feature_groups.split(",") if g.strip()]
    names = feature_names(groups)
    cols = [f"f_{n}" for n in names]
    df = to_frame(load_records(args.traces), args.label)
    if args.train_domains:
        keep = {d.strip() for d in args.train_domains.split(",")}
        df = df[df["domain"].isin(keep)].reset_index(drop=True)
    domains = sorted(df["domain"].unique())
    print(f"Label: {args.label} = {LABELS[args.label]}")
    print(f"Feature groups: {groups} ({len(names)} features) | model: {args.model_type}")
    print(f"Training rows: {len(df)} | tasks: {df['task_key'].nunique()} | domains: {domains}")

    print("\nHow often the label is 1 at each decision point (the headroom for stopping there):")
    table = df.pivot_table(index="domain", columns="dp_name", values="y", aggfunc="mean").reindex(columns=DP_NAMES)
    print((100 * table).round(1).to_string())

    x, y = df[cols].to_numpy(dtype=float), df["y"].to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        raise SystemExit("All labels are identical in these traces, so there is nothing to learn. "
                         "This means the later stages never (or always) change the answer here.")
    w = domain_weights(df["domain"])

    print("\nHeld-out quality (AUROC; 0.5 = chance):")
    if args.test_traces:
        test = to_frame(load_records(args.test_traces), args.label)
        params = fit(x, y, w, args.model_type, args.C)
        for dom, part in test.groupby("domain"):
            print(f"  train on {domains} -> test on {dom}: {auc(part['y'].to_numpy(), predict(params, part[cols].to_numpy(dtype=float))):.3f}  (n={len(part)})")
    elif len(domains) >= 2:
        for held in domains:
            tr, te = (df["domain"] != held).to_numpy(), (df["domain"] == held).to_numpy()
            if len(np.unique(y[tr])) < 2:
                print(f"  leave out {held}: skipped (training labels identical)")
                continue
            params = fit(x[tr], y[tr], domain_weights(df.loc[tr, "domain"]), args.model_type, args.C)
            print(f"  leave out {held}: {auc(y[te], predict(params, x[te])):.3f}  (n={int(te.sum())})")
    else:
        n_groups = df["task_key"].nunique()
        oof = np.full(len(df), np.nan)
        for tr, te in GroupKFold(n_splits=min(5, n_groups)).split(x, y, df["task_key"].to_numpy()):
            if len(np.unique(y[tr])) == 2:
                oof[te] = predict(fit(x[tr], y[tr], w[tr], args.model_type, args.C), x[te])
        ok = ~np.isnan(oof)
        print(f"  one domain only, task-grouped 5-fold: {auc(y[ok], oof[ok]):.3f}  (n={int(ok.sum())})")

    print("\nSingle features on the training rows (AUROC of the feature alone, better direction):")
    for name in ["check_all_pass", "agree_frac", "same_as_prev", "stable_streak", "dp_frac"]:
        if name in names:
            a = auc(y, df[f"f_{name}"].to_numpy())
            print(f"  {name:<16} {max(a, 1 - a):.3f}")

    params = fit(x, y, w, args.model_type, args.C)
    scores = predict(params, x)
    grid = sorted(set(np.round(np.quantile(scores, np.linspace(0.05, 0.95, args.grid_size)), 6).tolist()))
    meta = {"label": args.label, "feature_groups": groups, "train_domains": domains, "rows": int(len(df)),
            "train_auroc": auc(y, scores), "model_type": args.model_type}
    out = args.out.with_suffix(".pkl") if args.model_type == "gbt" else args.out
    if args.model_type == "gbt":
        TreeScorer(model=params["model"], feature_names=names, threshold_grid=grid, meta=meta).save(out)
    else:
        ChangeScorer(feature_names=names, mean=params["mean"], std=params["std"], coef=params["coef"],
                     intercept=params["intercept"], threshold_grid=grid, meta=meta).save(out)
        order = np.argsort(-np.abs(params["coef"]))[:8]
        print("\nLargest weights (positive = more likely to change):")
        for i in order:
            print(f"  {names[i]:<18} {params['coef'][i]:+.3f}")
    print(f"\nSaved scorer to {out} (training AUROC {meta['train_auroc']:.3f}, {len(grid)} thresholds)")


if __name__ == "__main__":
    main()
    