"""Math word problems with one numeric answer (GSM8K)."""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from las_mbpp.domains.base import Domain, hash_order

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|-?\.\d+")


def to_number(text: str) -> Optional[float]:
    cleaned = (text or "").replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


class MathDomain(Domain):
    name = "math"
    system_prompt = "You are a careful math problem solver."
    instruction = "Solve the math problem. Show short step-by-step reasoning."
    answer_format = "End with a final line in exactly this form:\n#### <number>"

    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="train" if split == "train" else "test")
        tasks = []
        for idx, rec in enumerate(ds):
            gold = to_number(str(rec["answer"]).split("####")[-1])
            if gold is None:
                continue
            tasks.append({"domain": self.name, "split": split, "task_id": idx, "question": rec["question"].strip(), "gold": gold})
        tasks = hash_order(tasks)
        return tasks[:limit] if limit else tasks

    def extract(self, task: Dict[str, Any], text: str) -> str:
        text = text or ""
        marked = re.findall(r"####\s*\$?\s*(" + _NUM.pattern + ")", text)
        found = marked or _NUM.findall(text[-300:])
        value = to_number(found[-1]) if found else None
        return "" if value is None else repr(round(value, 6))

    def same(self, task: Dict[str, Any], a: str, b: str) -> bool:
        x, y = to_number(a), to_number(b)
        return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1.0, abs(x), abs(y))

    def correct(self, task: Dict[str, Any], answer: str) -> bool:
        return self.same(task, answer, repr(task["gold"]))

    def fake_output(self, task: Dict[str, Any], rng: random.Random) -> str:
        value = task["gold"] if rng.random() < 0.65 else task["gold"] + rng.choice([1, -1, 10])
        return f"Step 1: compute.\n#### {value:g}"