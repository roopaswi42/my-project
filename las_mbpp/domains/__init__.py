"""Domain registry: code | humaneval | math | rag | mcq_<subset> (for example mcq_physics, mcq_health, mcq_medqa)."""
from __future__ import annotations

from las_mbpp.domains.base import Domain


def get_domain(name: str, **kwargs) -> Domain:
    key = name.strip().lower()
    if key == "code":
        from las_mbpp.domains.code import CodeDomain

        return CodeDomain(**kwargs)
    if key == "humaneval":
        from las_mbpp.domains.humaneval import HumanEvalDomain

        return HumanEvalDomain(**kwargs)
    if key == "math":
        from las_mbpp.domains.math_qa import MathDomain

        return MathDomain()
    if key == "math_hard":
        from las_mbpp.domains.math_hard import MathHardDomain

        return MathHardDomain()
    if key == "rag":
        from las_mbpp.domains.rag import RagDomain

        return RagDomain()
    if key.startswith("mcq_"):
        from las_mbpp.domains.mcq import McqDomain

        return McqDomain(subset=key[len("mcq_"):])
    raise ValueError(f"Unknown domain '{name}'. Use code, humaneval, math, rag, or mcq_<subset>.")
