"""The stop controller's decision rule, shared by replay, deployment and certification."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from las_mbpp.skip.vetoes import fired

COST_KEYS = ["calls", "in_tok", "out_tok", "llm_sec"]
REPAIR_DP = "first"  # the 'check and repair now' shortcut is taken only right after the first agent


def simple_rule(dp: Dict[str, Any]) -> str:
    """The training-free rule. Returns continue | exit | repair | vote.

    Runnable check:      after the first agent, stop if it passes, otherwise one repair call and stop.
    No check, code task: after the first agent, the three agents vote on its code (all YES = stop); else full workflow.
    No check otherwise:  stop as soon as all three agents give the same answer.
    """
    f = dp["features"]
    if f.get("has_check", 0.0) >= 1.0:
        if dp["name"] != REPAIR_DP:
            return "continue"
        return "exit" if f.get("check_all_pass", 0.0) >= 1.0 else "repair"
    if dp.get("can_vote"):
        return "vote" if dp["name"] == REPAIR_DP else "continue"
    return "exit" if f.get("unanimous", 0.0) >= 1.0 else "continue"


def choose_action(dp: Dict[str, Any], score: float, tau: Optional[float], *, vetoes: Sequence[str],
                  allow_repair: bool, allowed: Sequence[str]) -> str:
    """continue | exit | repair for one decision point. tau=None means 'nothing certified yet: never stop'."""
    if tau is None or dp["name"] not in allowed:
        return "continue"
    if fired(dp["features"], vetoes):
        can_repair = allow_repair and dp["name"] == REPAIR_DP and dp["features"].get("has_check", 0.0) > 0
        return "repair" if can_repair else "continue"
    return "exit" if score <= tau else "continue"


def outcome(dps: List[Dict[str, Any]], scores: Sequence[float], tau: Optional[float], **rule: Any) -> Optional[Dict[str, Any]]:
    """What the controller with threshold tau would have done on a task whose FULL workflow was observed.

    Returns None when it would not have stopped early; otherwise where it stops, its cost,
    whether its answer differs from the full-workflow answer, and (for scoring only) whether it is correct.
    """
    for dp, score in zip(dps, scores):
        action = choose_action(dp, score, tau, **rule)
        if action == "exit":
            return {"action": "exit", "dp_index": dp["index"], "changed": not dp["same_as_final"],
                    "correct": bool(dp["correct"]), "cost": dict(dp["cum"])}
        if action == "repair" and "repair" in dp:
            rep = dp["repair"]
            return {"action": "repair", "dp_index": dp["index"], "changed": not rep["same_as_final"],
                    "correct": bool(rep["correct"]), "cost": {k: dp["cum"][k] + rep["extra"][k] for k in COST_KEYS}}
    return None
