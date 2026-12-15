#!/usr/bin/env python3
"""Check a gate judge on full-workflow traces and choose gate_threshold.

  # how good is the judge that produced the run (scores already logged in the CSVs)?
  python scripts/tune_gate.py --runs results/<trace_run> --split validation

  # score the same rows with a new checkpoint and choose its threshold
  python scripts/tune_gate.py --runs results/<trace_run> --split validation \
      --checkpoint artifacts/gate/qwen_gate.pt
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import List, Optional

import pandas as pd


def load_gated_rows(run_dirs: List[str], split: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for d in run_dirs for p in sorted(glob.glob(str(Path(d) / split / "task_*.csv")))]
    if not frames:
        raise RuntimeError(f"No task CSVs found under {run_dirs} for split '{split}'.")
    df = pd.concat(frames, ignore_index=True)
    for col in ["distilbert_score", "local_agreement_score", "spec_adherence_score", "agent_history_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["distilbert_score"]).copy()
    df["output_code"] = df["output_code"].fillna("").astype(str)
    df["label"] = df["is_correct"].astype(str).str.strip().str.lower().isin({"true", "1"}).astype(int)
    return df


def score_with_checkpoint(codes: List[str], checkpoint: Path, model_name: str, max_length: int) -> List[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.to(device).eval()
    out: List[float] = []
    with torch.no_grad():
        for start in range(0, len(codes), 32):
            enc = tokenizer(codes[start : start + 32], truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
            out.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return out


def auroc(labels: pd.Series, scores: pd.Series) -> float:
    pos, neg = int(labels.sum()), int((1 - labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = scores.rank(method="average")
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def threshold_table(labels: pd.Series, gate: pd.Series) -> pd.DataFrame:
    records = []
    for step in range(0, 201):
        t = step / 200.0
        passed = gate >= t
        tp = int(((labels == 1) & passed).sum())
        records.append(
            {
                "threshold": t,
                "pass_rate": float(passed.mean()),
                "accuracy": float((passed.astype(int) == labels).mean()),
                "precision": tp / int(passed.sum()) if passed.sum() else float("nan"),
                "recall": tp / int(labels.sum()) if labels.sum() else float("nan"),
            }
        )
    return pd.DataFrame(records)


def report(name: str, df: pd.DataFrame, judge: pd.Series, weights: List[float], current: Optional[float], min_precision: float) -> None:
    w_d, w_a, w_s, w_h = weights
    gate = (
        w_d * judge
        + w_a * df["local_agreement_score"].fillna(1.0)
        + w_s * df["spec_adherence_score"].fillna(0.0)
        + w_h * df["agent_history_score"].fillna(0.0)
    )
    labels = df["label"]
    table = threshold_table(labels, gate)
    print(f"== {name}")
    print(f"  rows: {len(df)} | share of correct stage outputs: {labels.mean():.3f}")
    print(f"  AUROC of the judge alone: {auroc(labels, judge):.3f}   (0.5 = no better than chance)")
    print(f"  AUROC of the full gate score: {auroc(labels, gate):.3f}")
    if current is not None:
        row = table.iloc[(table["threshold"] - current).abs().idxmin()]
        print(
            f"  at the current threshold {current:.3f}: pass_rate={row['pass_rate']:.3f} "
            f"accuracy={row['accuracy']:.3f} precision={row['precision']:.3f} recall={row['recall']:.3f}"
        )
    best = table.sort_values(["accuracy", "threshold"], ascending=[False, False]).iloc[0]
    print(
        f"  paper's rule (maximise accuracy): gate_threshold={best['threshold']:.3f} "
        f"accuracy={best['accuracy']:.3f} precision={best['precision']:.3f} recall={best['recall']:.3f}"
    )
    safe = table[(table["precision"] >= min_precision) & (table["pass_rate"] > 0)]
    if len(safe):
        pick = safe.sort_values("threshold").iloc[0]
        print(
            f"  conservative (precision >= {min_precision:.2f}): gate_threshold={pick['threshold']:.3f} "
            f"pass_rate={pick['pass_rate']:.3f} precision={pick['precision']:.3f} recall={pick['recall']:.3f}"
        )
    else:
        print(f"  conservative: no threshold reaches precision {min_precision:.2f} on these rows")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a gate judge and choose gate_threshold.")
    ap.add_argument("--runs", type=str, nargs="+", required=True)
    ap.add_argument("--split", type=str, default="validation")
    ap.add_argument("--checkpoint", type=Path, default=None, help="New checkpoint to score the rows with.")
    ap.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--weights", type=float, nargs=4, default=[0.85, 0.07, 0.06, 0.02], metavar=("DISTIL", "AGREE", "SPEC", "HIST"))
    ap.add_argument("--current_threshold", type=float, default=0.803)
    ap.add_argument("--min_precision", type=float, default=0.90)
    args = ap.parse_args()

    df = load_gated_rows(args.runs, args.split)
    report("judge that produced these runs (logged scores)", df, df["distilbert_score"], args.weights, args.current_threshold, args.min_precision)
    if args.checkpoint is not None:
        new_scores = pd.Series(
            score_with_checkpoint(df["output_code"].tolist(), args.checkpoint, args.model_name, args.max_length),
            index=df.index,
        )
        report(f"new checkpoint {args.checkpoint}", df, new_scores, args.weights, None, args.min_precision)


if __name__ == "__main__":
    main()