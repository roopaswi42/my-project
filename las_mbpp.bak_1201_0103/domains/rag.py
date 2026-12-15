"""Question answering over supplied paragraphs (HotpotQA, distractor setting). No retriever is needed.

The workflow first sees only the few paragraphs that share the most words with the question.
The 'check' asks whether the answer is literally supported by what was shown; the 'repair' step
reveals ALL paragraphs and answers again. So this domain, like code, has a stage that brings new information.
"""
from __future__ import annotations

import random
import re
import string
from typing import Any, Dict, List, Optional

from las_mbpp.domains.base import Domain, hash_order, hash_split

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    text = (text or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return " ".join(_ARTICLES.sub(" ", text).split())


def f1(a: str, b: str) -> float:
    ta, tb = normalize(a).split(), normalize(b).split()
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


class RagDomain(Domain):
    name = "rag"
    has_check = True
    system_prompt = "You answer questions using only the given paragraphs."
    instruction = "Answer the question using the paragraphs. Show short reasoning."
    answer_format = "End with a final line in exactly this form:\nAnswer: <a short phrase>"

    def __init__(self, shown_paragraphs: int = 3, match_f1: float = 0.8) -> None:
        self.shown_paragraphs = int(shown_paragraphs)
        self.match_f1 = float(match_f1)

    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        tasks: List[Dict[str, Any]] = []
        for rec in ds:
            ctx = rec["context"]
            paragraphs = [f"{title}: {' '.join(s.strip() for s in sents)}" for title, sents in zip(ctx["title"], ctx["sentences"])]
            q_words = set(normalize(rec["question"]).split())
            ranked = sorted(paragraphs, key=lambda p: -len(q_words & set(normalize(p).split())))
            tasks.append({"domain": self.name, "split": split, "task_id": rec["id"], "raw_question": rec["question"].strip(),
                          "gold": rec["answer"], "shown": ranked[: self.shown_paragraphs], "hidden": ranked[self.shown_paragraphs:]})
        tasks = hash_order(hash_split(tasks, split))  # train and test are two halves of the validation set
        return tasks[:limit] if limit else tasks

    def question(self, task: Dict[str, Any]) -> str:
        paras = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(task["shown"]))
        return f"{task['raw_question']}\n\nParagraphs:\n{paras}"

    def extract(self, task: Dict[str, Any], text: str) -> str:
        marked = re.findall(r"[Aa]nswer\s*:\s*(.+)", text or "")
        return marked[-1].strip(" \"'.") if marked else ""

    def same(self, task: Dict[str, Any], a: str, b: str) -> bool:
        return bool(a) and bool(b) and (normalize(a) == normalize(b) or f1(a, b) >= self.match_f1)

    def correct(self, task: Dict[str, Any], answer: str) -> bool:
        return self.same(task, answer, task["gold"])

    def evidence(self, task: Dict[str, Any], answer: str) -> Dict[str, float]:
        if not answer:
            return {"parsed": 0.0, "check_pass_frac": 0.0, "check_all_pass": 0.0}
        shown = normalize(" ".join(task["shown"]))
        shown_words = set(shown.split())
        words = normalize(answer).split()
        frac = sum(1 for w in words if w in shown_words) / max(1, len(words))
        literal = normalize(answer) in shown or normalize(answer) in {"yes", "no"}
        return {"parsed": 1.0, "check_pass_frac": frac, "check_all_pass": 1.0 if literal else 0.0}

    def check_feedback(self, task: Dict[str, Any], answer: str) -> str:
        start = len(task["shown"])
        return "\n".join(f"[{start + i + 1}] {p}" for i, p in enumerate(task["hidden"]))

    def prompt(self, stage: str, task: Dict[str, Any], **ctx: Any) -> str:
        if stage == "repair":
            return (
                "More paragraphs are now available. Check the current answer against ALL paragraphs and correct it if needed.\n\n"
                f"Question:\n{self.question(task)}\n{ctx['feedback']}\n\nCurrent answer:\n{ctx['current']}\n\n{self.answer_format}"
            )
        return super().prompt(stage, task, **ctx)

    def fake_output(self, task: Dict[str, Any], rng: random.Random) -> str:
        answer = task["gold"] if rng.random() < 0.65 else rng.choice(["Paris", "1999", "no"])
        return f"Reasoning: read the paragraphs.\nAnswer: {answer}"