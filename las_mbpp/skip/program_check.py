"""Program check for math tasks: ask the model for a short Python program, run it, and use its result as new evidence."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from las_mbpp.sandbox import run_isolated

PROGRAM_SYSTEM = "You are a careful programmer."
PROGRAM_PROMPT = (
    "Write a short Python program that computes the answer to the problem below.\n"
    "Define a function solve() that takes no arguments and returns one number.\n"
    "Use plain arithmetic with clearly named variables. Do not print anything and do not read input.\n\n"
    "Problem:\n{question}\n\n"
    "Return only one Python code block."
)
TICKS = "`" * 3
FENCE = re.compile(TICKS + r"(?:python|py)?\s*\n(.*?)" + TICKS, re.S)


def _run_program(code: str) -> float:
    scope: Dict[str, Any] = {"__name__": "program"}
    exec(code, scope)  # noqa: S102 - runs in a child process that is killed on timeout
    return float(scope["solve"]())


def program_value(text: str, timeout_sec: float = 5.0) -> Optional[float]:
    blocks = FENCE.findall(text or "")
    code = blocks[-1] if blocks else (text or "")
    if "def solve" not in code:
        return None
    status, value = run_isolated(_run_program, (code,), timeout_sec)
    if status != "ok" or value is None or value != value or abs(value) == float("inf"):
        return None
    return float(value)


def program_answer(text: str, timeout_sec: float = 5.0) -> str:
    """The program's result as an answer string, or '' when there is no usable program."""
    value = program_value(text, timeout_sec)
    return "" if value is None else repr(round(value, 6))
