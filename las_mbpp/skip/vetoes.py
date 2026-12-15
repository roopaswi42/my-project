"""Hard rules: when one fires, plain early exit is forbidden at that decision point."""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

VETOES: Dict[str, Callable[[Dict[str, float]], bool]] = {
    # an available check (for code: the visible tests) did not fully pass
    "check_failed": lambda f: f.get("has_check", 0.0) > 0 and f.get("check_all_pass", 0.0) < 1.0,
    # no usable answer could be read from the model's reply
    "no_answer": lambda f: f.get("parsed", 0.0) < 1.0,
}


def fired(features: Dict[str, float], active: Sequence[str] = tuple(VETOES)) -> List[str]:
    unknown = [name for name in active if name not in VETOES]
    if unknown:
        raise ValueError(f"Unknown vetoes {unknown}. Choose from {sorted(VETOES)}.")
    return [name for name in active if VETOES[name](features)]
