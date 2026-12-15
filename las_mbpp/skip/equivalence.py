"""'Same answer' check for code without gold labels: compare behaviour on probe inputs.

Probe inputs come only from the tests the workflow is allowed to see, plus simple mutations of them.
"""
from __future__ import annotations

import ast
import json
import random
from typing import Any, Dict, List, Sequence, Tuple

from las_mbpp.sandbox import run_isolated, signature_worker


def _dedupe(items: Sequence[str]) -> List[str]:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def calls_from_tests(tests: Sequence[str], function_name: str) -> List[str]:
    """Extract `fn(args)` call expressions from assert statements. Expected values are not used."""
    calls: List[str] = []
    for test in tests or []:
        try:
            tree = ast.parse(test)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function_name:
                calls.append(ast.unparse(node))
    return _dedupe(calls)


def _mutations(value: Any) -> List[Any]:
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return [value + 1, value - 1, 0, -value] if value else [1, -1]
    if isinstance(value, float):
        return [0.0, -value, value * 2]
    if isinstance(value, str):
        return ["", value[::-1], value + value[:1], value.upper(), value[:1]]
    if isinstance(value, list):
        return [[], value[::-1], value[:1], value + value]
    if isinstance(value, tuple):
        return [(), value[::-1], value[:1]]
    if isinstance(value, dict):
        return [{}]
    return []


def mutate_calls(calls: Sequence[str], function_name: str, *, max_total: int = 24, seed: int = 0) -> List[str]:
    """Type-based fuzzing of literal arguments. Costs no LLM call."""
    out: List[str] = list(calls)
    for call in calls:
        try:
            node = ast.parse(call, mode="eval").body
            if not isinstance(node, ast.Call) or node.keywords:
                continue
            args = [ast.literal_eval(arg) for arg in node.args]
        except (ValueError, SyntaxError):
            continue
        for pos, arg in enumerate(args):
            for new in _mutations(arg):
                mutated = list(args)
                mutated[pos] = new
                out.append(f"{function_name}({', '.join(repr(a) for a in mutated)})")
    out = _dedupe(out)
    if len(out) > max_total:
        head = list(calls)[:max_total]
        rest = [c for c in out if c not in set(head)]
        random.Random(seed).shuffle(rest)
        out = head + rest[: max_total - len(head)]
    return out


def normalize_code(code: str) -> str:
    try:
        return ast.unparse(ast.parse(code or ""))
    except (SyntaxError, ValueError):
        return (code or "").strip()


class BehaviorOracle:
    """Caches behaviour signatures of candidate programs for one task."""

    MODES = ("both_return", "strict", "visible")

    def __init__(self, *, setup_code: str, calls: Sequence[str], timeout_sec: float = 20.0, per_call_timeout: float = 1.0,
                 mode: str = "both_return", n_visible: int = 0) -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unknown equivalence mode '{mode}'. Choose from {self.MODES}.")
        self.mode = mode
        self.n_visible = int(n_visible)  # the first n_visible calls come straight from the visible tests
        self.setup_code = setup_code or ""
        self.calls = list(calls)
        self.timeout_sec = float(timeout_sec)
        self.per_call_timeout = float(per_call_timeout)
        self._cache: Dict[str, Tuple[str, ...]] = {}

    def signature(self, code: str) -> Tuple[str, ...]:
        key = normalize_code(code)
        if key not in self._cache:
            if not self.calls:
                sig: Tuple[str, ...] = ()
            else:
                status, result = run_isolated(
                    signature_worker, (code, self.setup_code, self.calls, self.per_call_timeout), self.timeout_sec
                )
                if status == "ok":
                    sig = tuple(json.dumps(item, sort_keys=True, default=str) for item in result)
                else:
                    sig = tuple(f'["{status}"]' for _ in self.calls)
            self._cache[key] = sig
        return self._cache[key]

    def same(self, code_a: str, code_b: str) -> bool:
        if normalize_code(code_a) == normalize_code(code_b):
            return True
        if not self.calls:
            return False
        sig_a, sig_b = self.signature(code_a), self.signature(code_b)
        if self.mode == "strict":  # equal on every probe input, including how they fail
            return sig_a == sig_b
        if self.mode == "visible":  # equal on the inputs taken from the visible tests
            return sig_a[: self.n_visible] == sig_b[: self.n_visible]
        # both_return: equal on every probe input where both programs return a value;
        # inputs on which either one raises or times out are ignored (they are usually invalid inputs)
        pairs = [(x, y) for x, y in zip(sig_a, sig_b) if x.startswith('["ok"') and y.startswith('["ok"')]
        if not pairs:
            return sig_a[: self.n_visible] == sig_b[: self.n_visible]
        return all(x == y for x, y in pairs)

    def exception_fraction(self, code: str) -> float:
        sig = self.signature(code)
        if not sig:
            return 0.0
        return sum(1 for item in sig if not item.startswith('["ok"')) / len(sig)