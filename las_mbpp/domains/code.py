"""Code domain (MBPP sanitized). Uses the authors' prompts and evaluator so the workflow matches the baseline."""
from __future__ import annotations

import ast
import random
from typing import Any, Dict, List, Optional

from las_mbpp.domains.base import Domain
from las_mbpp.prompts import (
    CODING_SYSTEM_PROMPT,
    CONSENSUS_SYSTEM_PROMPT,
    build_consensus_prompt,
    build_debate_initial_prompt,
    build_debate_revision_prompt,
    build_error_correction_prompt,
    build_reflection_prompt,
    build_verification_prompt,
)
from las_mbpp.skip.equivalence import BehaviorOracle, calls_from_tests, mutate_calls


class CodeDomain(Domain):
    name = "code"
    has_check = True
    system_prompt = CODING_SYSTEM_PROMPT
    consensus_system_prompt = CONSENSUS_SYSTEM_PROMPT

    def __init__(self, eval_timeout_sec: float = 60.0, tests_preview_limit: int = 20, equivalence: str = "both_return") -> None:
        self.eval_timeout_sec = float(eval_timeout_sec)
        self.tests_preview_limit = int(tests_preview_limit)
        self.equivalence = equivalence

    def load_tasks(self, split: str, limit: Optional[int] = None, visible_k: int = 1) -> List[Dict[str, Any]]:
        from las_mbpp.workflows.mbpp_las_distilbert import load_mbpp_sanitized_tasks

        tasks = load_mbpp_sanitized_tasks(split=split, limit=limit)
        for task in tasks:
            task["domain"] = self.name
            task["question"] = task["description"]
            task["all_tests"] = list(task["tests"])
            if visible_k > 0:
                task["tests"] = task["all_tests"][:visible_k]
        return tasks

    # ---- answers --------------------------------------------------------
    def extract(self, task: Dict[str, Any], text: str) -> str:
        from las_mbpp.workflows.mbpp_las_distilbert import strip_to_code

        code = strip_to_code(text or "", expected_name=task.get("function_name"))
        return code if "def " in code else ""

    def shown(self, task: Dict[str, Any], text: str, answer: str) -> str:
        return answer

    def _oracle(self, task: Dict[str, Any]) -> BehaviorOracle:
        if "_oracle" not in task:
            name = task["function_name"]
            visible = calls_from_tests(task["tests"], name)
            calls = mutate_calls(visible, name, seed=int(task["task_id"]))
            task["_oracle"] = BehaviorOracle(setup_code=task.get("setup_code", ""), calls=calls,
                                             mode=self.equivalence, n_visible=len(visible))
        return task["_oracle"]

    def same(self, task: Dict[str, Any], a: str, b: str) -> bool:
        return bool(a) and bool(b) and self._oracle(task).same(a, b)

    def _run(self, task: Dict[str, Any], answer: str, tests: List[str]) -> Dict[str, Any]:
        from las_mbpp.workflows.mbpp_las_distilbert import evaluate_code

        cache = task.setdefault("_eval_cache", {})
        key = (answer, len(tests))
        if key not in cache:
            cache[key] = evaluate_code({**task, "tests": tests}, answer, timeout_sec=self.eval_timeout_sec)
        return cache[key]

    def correct(self, task: Dict[str, Any], answer: str) -> bool:
        return bool(answer) and bool(self._run(task, answer, task["all_tests"]).get("passed_all"))

    def evidence(self, task: Dict[str, Any], answer: str) -> Dict[str, float]:
        if not answer:
            return {"parsed": 0.0, "check_pass_frac": 0.0, "check_all_pass": 0.0, "exc_frac": 1.0}
        try:
            ast.parse(answer)
            parsed = 1.0
        except SyntaxError:
            parsed = 0.0
        res = self._run(task, answer, task["tests"])
        total = max(1, int(res.get("total_count", 0) or 0))
        return {
            "parsed": parsed,
            "check_pass_frac": float(res.get("pass_count", 0) or 0) / total,
            "check_all_pass": 1.0 if res.get("passed_all") else 0.0,
            "exc_frac": self._oracle(task).exception_fraction(answer),
        }

    def check_feedback(self, task: Dict[str, Any], answer: str) -> str:
        from las_mbpp.workflows.mbpp_las_distilbert import build_test_feedback

        return build_test_feedback(self._run(task, answer, task["tests"]))

    # ---- prompts: the authors' builders, unchanged -----------------------
    def prompt(self, stage: str, task: Dict[str, Any], **ctx: Any) -> str:
        common = dict(
            task_description=task["description"],
            function_stub=task["prompt_stub"],
            function_name_from_tests=task["function_name"],
        )
        tests = dict(tests=task["tests"], tests_preview_limit=self.tests_preview_limit)
        if stage == "initial":
            return build_debate_initial_prompt(**common, **tests, agent_name=ctx["agent"], include_official_test_examples=False)
        if stage == "revise":
            return build_debate_revision_prompt(
                **common, **tests, agent_name=ctx["agent"], own_code=ctx["own"], peer_codes=ctx["peers"],
                include_official_test_examples=False,
            )
        if stage == "consensus":
            return build_consensus_prompt(**common, **tests, candidate_codes=ctx["candidates"], include_official_test_examples=False)
        if stage == "reflect":
            return build_reflection_prompt(**common, selected_code=ctx["current"])
        if stage == "verify":
            return build_verification_prompt(**common, **tests, reflected_code=ctx["current"], include_official_test_examples=False)
        if stage == "repair":
            return build_error_correction_prompt(**common, **tests, verified_code=ctx["current"], test_feedback=ctx["feedback"])
        raise ValueError(f"Unknown stage '{stage}'.")

    def fake_output(self, task: Dict[str, Any], rng: random.Random) -> str:
        roll = rng.random()
        if roll < 0.65:
            body = task.get("reference_code", "")
        elif roll < 0.85:
            body = f"def {task['function_name']}(*args, **kwargs):\n    return None"
        else:
            body = f"def {task['function_name']}(*args, **kwargs):\n    return 0"
        fence = "`" * 3
        return f"{fence}python\n{body}\n{fence}"