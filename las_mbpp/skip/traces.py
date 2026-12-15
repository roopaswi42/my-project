"""Read traces.jsonl files written by the workflow runner."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from las_mbpp.skip.features import ALL_FEATURES

LABELS = {
    "change": "the later stages changed the answer (no gold labels needed)",
    "change_text": "the later stages changed the answer text (exact string match)",
    "gold": "the answer is wrong (needs gold labels; supervised upper bound)",
}


def load_records(paths: Iterable[Any]) -> List[Dict[str, Any]]:
    """Each path is a run folder or a traces.jsonl file. Only tasks whose full workflow was observed are kept."""
    records: List[Dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        path = path / "traces.jsonl" if path.is_dir() else path
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("full") is not None:
                        rec["task_key"] = f"{rec['domain']}/{rec['split']}/{rec['task_id']}/{path.parent.name}"
                        records.append(rec)
    if not records:
        raise RuntimeError(f"No full-workflow records found in {list(paths)}.")
    return records


def label_of(dp: Dict[str, Any], label: str) -> int:
    if label == "change":
        return 0 if dp["same_as_final"] else 1
    if label == "change_text":
        return 0 if dp["same_text_as_final"] else 1
    if label == "gold":
        return 0 if dp["correct"] else 1
    raise ValueError(f"Unknown label '{label}'. Choose from {sorted(LABELS)}.")


def to_frame(records: List[Dict[str, Any]], label: str = "change") -> pd.DataFrame:
    rows = []
    for rec in records:
        for dp in rec["dps"]:
            row = {"domain": rec["domain"], "task_key": rec["task_key"], "dp_index": dp["index"], "dp_name": dp["name"],
                   "y": label_of(dp, label), "correct": bool(dp["correct"]), "full_correct": bool(rec["full"]["correct"])}
            row.update({f"f_{name}": float(dp["features"].get(name, 0.0)) for name in ALL_FEATURES})
            rows.append(row)
    return pd.DataFrame(rows)