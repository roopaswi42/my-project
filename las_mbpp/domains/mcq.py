"""Multiple-choice questions. subset = an MMLU-Pro category (physics, chemistry, biology, health, ...) or 'medqa'."""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from las_mbpp.domains.base import Domain, hash_order, hash_split

LETTERS = "ABCDEFGHIJ"


class McqDomain(Domain):
    system_prompt = "You are a careful expert answering multiple-choice questions."
    instruction = "Answer the multiple-choice question. Show short reasoning."
    answer_format = ("End with a final line in exactly this form:\nAnswer: <letter>\n"
                     "That final line must contain only the word Answer, a colon and ONE option letter. "
                     "Do not write the option text on it and do not write anything after it.")

    def __init__(self, subset: str = "physics") -> None:
        self.subset = subset.strip().lower()
        self.name = f"mcq_{self.subset}"

    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        tasks: List[Dict[str, Any]] = []
        if self.subset == "medqa":
            ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train" if split == "train" else "test")
            for idx, rec in enumerate(ds):
                options = rec["options"]
                letters = sorted(options)
                tasks.append(self._task(split, idx, rec["question"], [options[k] for k in letters], str(rec["answer_idx"]).strip().upper()))
        else:
            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            for rec in ds:
                if str(rec["category"]).strip().lower() != self.subset:
                    continue
                tasks.append(self._task(split, rec["question_id"], rec["question"], list(rec["options"]), str(rec["answer"]).strip().upper()))
            if not tasks:
                raise RuntimeError(f"No MMLU-Pro questions found for category '{self.subset}'.")
            tasks = hash_split(tasks, split)  # MMLU-Pro has no train split
        tasks = hash_order(tasks)
        return tasks[:limit] if limit else tasks

    def _task(self, split: str, task_id: Any, question: str, options: List[str], gold: str) -> Dict[str, Any]:
        lines = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options))
        return {
            "domain": self.name, "split": split, "task_id": task_id, "n_options": len(options),
            "question": f"{str(question).strip()}\n\nOptions:\n{lines}", "gold": gold,
        }

    def extract(self, task: Dict[str, Any], text: str) -> str:
        """The chosen option letter, or '' when the reply does not clearly choose one."""
        text = text or ""
        valid = LETTERS[: int(task.get("n_options", 4))]
        end = r"(?![A-Za-z])"
        # 1. an explicit answer: "Answer: F", "Answer: **F**", "the answer is (F)", "answer is option F"
        marked = re.findall(rf"[Aa]nswer\s*(?:is)?\s*[:\-]?\s*(?:[Oo]ption\s*)?[\*\(\[\s]*([{valid}]){end}", text)
        if marked:
            return marked[-1].upper()
        tail = text[-300:]
        # 2. the last line starts with a letter ("F", "F.", "(F) 2.30 eV"), or the end names one ("option F", "(F)", "**F**")
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        first = re.match(rf"[\*\(\[]*([{valid}])[\*\)\]]*(?:[\.:\)]|\s*$)", lines[-1]) if lines else None
        if first:
            return first.group(1)
        named = re.findall(rf"(?:[Oo]ption|[Cc]hoice)\s*[\*\(\[]*([{valid}]){end}|\(([{valid}])\)|\*\*([{valid}])\*\*", tail)
        if named:
            return next(x for x in named[-1] if x)
        # 3. the end of the reply repeats the text of exactly ONE option
        squeeze = lambda t: re.sub(r"[\s,]+", "", t.lower()).rstrip(".")  # noqa: E731
        options = {m.group(1): squeeze(m.group(2)) for m in re.finditer(rf"(?m)^([{valid}])\. (.+)$", str(task.get("question", "")).split("Options:")[-1])}
        body = squeeze(text[-500:])
        hits = {k: v for k, v in options.items() if len(v) >= 4 and v in body}
        hits = {k: v for k, v in hits.items() if not any(v != w and v in w for w in hits.values())}
        return next(iter(hits)) if len(hits) == 1 else ""

    def correct(self, task: Dict[str, Any], answer: str) -> bool:
        return bool(answer) and answer == task["gold"]

    def fake_output(self, task: Dict[str, Any], rng: random.Random) -> str:
        valid = LETTERS[: int(task.get("n_options", 4))]
        letter = task["gold"] if rng.random() < 0.65 else rng.choice(valid)
        return f"Reasoning: considered the options.\nAnswer: {letter}"