"""GSM-Hard: the GSM8K test questions with large, uncommon numbers (Gao et al., PAL, arXiv 2211.10435).

Exactly the same prompts, reader and workflow as GSM8K. The dataset has one split, so it is divided 50/50 by task id.
Two answers count as equal when they agree after rounding to cents: they differ by at most 0.01 AND by at most 1%
(many correct answers here are long decimals, and the 1% part keeps 0 from matching a small non-zero answer).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from las_mbpp.domains.base import hash_order, hash_split
from las_mbpp.domains.math_qa import MathDomain, to_number


class MathHardDomain(MathDomain):
    name = "math_hard"

    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        tasks: List[Dict[str, Any]] = []
        for idx, rec in enumerate(load_dataset("reasoning-machines/gsm-hard", split="train")):
            gold = to_number(str(rec["target"]))
            if gold is None or not math.isfinite(gold):
                continue
            tasks.append({"domain": self.name, "split": split, "task_id": idx, "question": str(rec["input"]).strip(), "gold": gold})
        tasks = hash_order(hash_split(tasks, split))
        return tasks[:limit] if limit else tasks

    def same(self, task: Dict[str, Any], a: str, b: str) -> bool:
        x, y = to_number(a), to_number(b)
        if x is None or y is None:
            return False
        diff, size = abs(x - y), max(abs(x), abs(y))
        return diff <= 1e-6 * size or (diff <= 0.01 and diff <= 0.01 * size)
