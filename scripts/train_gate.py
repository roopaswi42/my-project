#!/usr/bin/env python3
"""Create or train the DistilBERT gate checkpoint used by the LAS workflow.

  python scripts/train_gate.py init
      Writes an UNTRAINED placeholder so the LAS workflow can start. Use it only
      together with --gate_threshold 2.0 (the gate then never passes), to collect
      full-workflow traces with your own model.

  python scripts/train_gate.py train --runs results/<run_dir> [more run dirs]
      Fine-tunes the judge on (output_code -> is_correct) rows from those runs and
      overwrites the checkpoint with the best epoch on a held-out 20% of tasks.
"""
from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path
from typing import List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "gate" / "best_model_state.pt"
CODE_STAGES = {"debate_initial", "debate_final", "consensus", "reflection", "verification", "error_correction"}


def load_rows(run_dirs: List[str], split: str) -> pd.DataFrame:
    frames = []
    for run_dir in run_dirs:
        for path in sorted(glob.glob(str(Path(run_dir) / split / "task_*.csv"))):
            frames.append(pd.read_csv(path))
    if not frames:
        raise RuntimeError(f"No task CSVs found under {run_dirs} for split '{split}'.")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["stage_name"].isin(CODE_STAGES)].copy()
    df["output_code"] = df["output_code"].fillna("").astype(str)
    df = df[df["output_code"].str.strip() != ""]
    df["label"] = df["is_correct"].astype(str).str.strip().str.lower().isin({"true", "1"}).astype(int)
    return df.drop_duplicates(subset=["task_id", "output_code"])[["task_id", "output_code", "label"]]


def split_by_task(df: pd.DataFrame, val_frac: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    task_ids = sorted(df["task_id"].unique())
    random.Random(seed).shuffle(task_ids)
    n_val = max(1, int(round(len(task_ids) * val_frac)))
    val_ids = set(task_ids[:n_val])
    return df[~df["task_id"].isin(val_ids)], df[df["task_id"].isin(val_ids)]

def auroc(labels: List[int], scores: List[float]) -> float:
    """Chance that a correct example gets a higher score than an incorrect one (0.5 = no signal)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def cmd_init(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"Wrote UNTRAINED placeholder to {args.out}. Run LAS with --gate_threshold 2.0 until you train it.")


def cmd_train(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    df = load_rows(args.runs, args.split)
    train_df, val_df = split_by_task(df, args.val_frac, args.seed)
    print(f"rows: train={len(train_df)} val={len(val_df)} | positive rate: train={train_df['label'].mean():.3f} val={val_df['label'].mean():.3f}")
    if train_df["label"].nunique() < 2:
        raise RuntimeError("Training rows are all one class; the judge cannot be trained on these runs.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Weight the rarer class up so the judge does not just predict "correct" for everything.
    pos = float(train_df["label"].mean())
    class_weights = torch.tensor([pos, 1.0 - pos], dtype=torch.float, device=device) * 2.0
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    def batches(frame: pd.DataFrame, shuffle: bool):
        idx = list(range(len(frame)))
        if shuffle:
            random.shuffle(idx)
        for start in range(0, len(idx), args.batch_size):
            part = frame.iloc[idx[start : start + args.batch_size]]
            enc = tokenizer(
                part["output_code"].tolist(),
                truncation=True,
                padding=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            yield {k: v.to(device) for k, v in enc.items()}, torch.tensor(part["label"].tolist(), device=device)

    def evaluate(frame: pd.DataFrame) -> Tuple[float, float]:
        model.eval()
        probs: List[float] = []
        gold: List[int] = []
        with torch.no_grad():
            for enc, labels in batches(frame, shuffle=False):
                probs.extend(torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().tolist())
                gold.extend(labels.cpu().tolist())
        accuracy = sum(int((p >= 0.5) == bool(y)) for p, y in zip(probs, gold)) / max(1, len(gold))
        return accuracy, auroc(gold, probs)

    random.seed(args.seed)
    
    best_score = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for enc, labels in batches(train_df, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(**enc).logits, labels)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(labels)
        val_acc, val_auc = evaluate(val_df)
        print(f"epoch {epoch}: train_loss={total / len(train_df):.4f} val_acc={val_acc:.4f} val_auroc={val_auc:.4f}")
        # Select on AUROC: it uses the scores themselves, so it is far less jumpy than
        # accuracy on a small validation set. Fall back to accuracy if AUROC is undefined.
        score = val_auc if val_auc == val_auc else val_acc
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), args.out)
    majority = max(val_df["label"].mean(), 1.0 - val_df["label"].mean())
    print(
        f"Saved best checkpoint (selection score={best_score:.4f}; AUROC 0.5 = chance; "
        f"always-majority accuracy={majority:.4f}) to {args.out}"
    )

def main() -> None:
    ap = argparse.ArgumentParser(description="Create or train the LAS DistilBERT gate checkpoint.")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("init", "train"):
        sp = sub.add_parser(name)
        sp.add_argument("--model_name", type=str, default="distilbert-base-uncased")
        sp.add_argument("--out", type=Path, default=DEFAULT_OUT)
    tr = sub.choices["train"]
    tr.add_argument("--runs", type=str, nargs="+", required=True, help="Run directories under results/.")
    tr.add_argument("--split", type=str, default="train")
    tr.add_argument("--val_frac", type=float, default=0.2)
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--batch_size", type=int, default=16)
    tr.add_argument("--lr", type=float, default=2e-5)
    tr.add_argument("--max_length", type=int, default=512)
    tr.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"init": cmd_init, "train": cmd_train}[args.command](args)


if __name__ == "__main__":
    main()