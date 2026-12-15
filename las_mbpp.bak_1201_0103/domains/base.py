"""The interface every task domain implements. The workflow runner only talks to this interface."""
from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional


def stable_hash(text: str) -> int:
    return int(hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:12], 16)


def hash_split(tasks: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    """For datasets without a usable train split: a fixed 50/50 partition by task id."""
    want = 0 if split == "train" else 1
    return [t for t in tasks if stable_hash(f"split/{t['task_id']}") % 2 == want]


def hash_order(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A fixed pseudo-random order, so that --limit takes an unbiased sample."""
    return sorted(tasks, key=lambda t: stable_hash(f"order/{t['task_id']}"))


class Domain:
    name = "base"
    has_check = False  # True when an answer can be checked by running something the workflow may see
    system_prompt = "You are a careful problem solver."
    consensus_system_prompt = "You are a senior reviewer selecting the strongest candidate answer.\nReturn strict JSON only."
    instruction = "Solve the problem."
    answer_format = "Give your final answer on the last line."

    # ---- data -----------------------------------------------------------
    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def question(self, task: Dict[str, Any]) -> str:
        return str(task["question"])

    # ---- answers --------------------------------------------------------
    def extract(self, task: Dict[str, Any], text: str) -> str:
        """The answer inside a model reply, or '' when none can be found."""
        raise NotImplementedError

    def shown(self, task: Dict[str, Any], text: str, answer: str) -> str:
        """What other agents see of this reply (reasoning included, capped)."""
        return (text or "").strip()[-2000:]

    def same(self, task: Dict[str, Any], a: str, b: str) -> bool:
        """Label-free 'same answer' check. Must not use the gold answer."""
        return bool(a) and a == b

    def correct(self, task: Dict[str, Any], answer: str) -> bool:
        """Gold check. Used only for scoring and for the supervised upper-bound ablation."""
        raise NotImplementedError

    def evidence(self, task: Dict[str, Any], answer: str) -> Dict[str, float]:
        """Checks the workflow may run on an answer. Keys left out are treated as 'not available'."""
        return {"parsed": 1.0 if answer else 0.0}

    def check_feedback(self, task: Dict[str, Any], answer: str) -> str:
        return ""

    # ---- prompts (generic; the code domain overrides them) ---------------
    def prompt(self, stage: str, task: Dict[str, Any], **ctx: Any) -> str:
        q = f"Question:\n{self.question(task)}\n\n"
        if stage == "initial":
            return f"You are Debate Agent {ctx['agent']}.\n{self.instruction}\n\n{q}{self.answer_format}"
        if stage == "revise":
            peers = "\n\n".join(f"Agent {name} answer:\n{text}" for name, text in sorted(ctx["peers"].items()))
            return (
                f"You are Debate Agent {ctx['agent']} in the final debate round.\n"
                "Revise your answer after reading the other agents' answers.\n\n"
                f"{q}Your previous answer:\n{ctx['own']}\n\nOther agents' answers:\n{peers}\n\n{self.answer_format}"
            )
        if stage == "consensus":
            cands = "\n\n".join(f"Candidate {name}:\n{text}" for name, text in sorted(ctx["candidates"].items()))
            return (
                "Select the single best answer from candidates A, B, and C.\n\n"
                f"{q}Candidate answers:\n{cands}\n\n"
                'Return strict JSON with this schema only:\n{"selected_agent": "A|B|C", "reason": "short reason"}'
            )
        if stage == "reflect":
            return f"Reflect on the selected answer and improve it if needed.\n\n{q}Selected answer:\n{ctx['current']}\n\n{self.answer_format}"
        if stage == "verify":
            return (
                "Verify this answer against the question and likely mistakes.\nIf you find issues, fix them.\n\n"
                f"{q}Current answer:\n{ctx['current']}\n\n{self.answer_format}"
            )
        raise ValueError(f"Stage '{stage}' is not defined for domain '{self.name}'.")

    # ---- offline testing ------------------------------------------------
    def fake_output(self, task: Dict[str, Any], rng: random.Random) -> str:
        """A canned reply for --llm_api fake (pipeline tests without a GPU)."""
        raise NotImplementedError