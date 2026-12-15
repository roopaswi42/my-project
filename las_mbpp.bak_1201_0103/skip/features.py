"""Features of a decision point. Nothing here reads the task content or the gold answer.

Features are organised in named groups so that each group can be switched off in an ablation.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence

DP_NAMES = ["first", "debate_initial", "debate_final", "consensus", "reflection", "verification"]

GROUPS: Dict[str, List[str]] = {
    "position": ["dp_frac"] + [f"dp_{name}" for name in DP_NAMES],
    "agreement": ["n_cands", "agree_frac", "unanimous", "prov_in_majority"],
    "stability": ["has_prev", "same_as_prev", "same_as_first", "change_rate", "stable_streak"],
    "effort": ["ans_len_log", "q_len_log", "out_tok_log"],
    "evidence": ["parsed", "check_pass_frac", "check_all_pass", "exc_frac"],
    "missing": ["has_check", "has_exc"],
}
ALL_FEATURES: List[str] = [name for names in GROUPS.values() for name in names]


def feature_names(groups: Sequence[str]) -> List[str]:
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise ValueError(f"Unknown feature groups {unknown}. Choose from {sorted(GROUPS)}.")
    return [name for g in groups for name in GROUPS[g]]


def cluster(answers: Sequence[str], same: Callable[[str, str], bool]) -> List[int]:
    """Greedy grouping of answers by the domain's 'same answer' check. Empty answers stay alone."""
    reps: List[str] = []
    ids: List[int] = []
    for ans in answers:
        hit = next((i for i, rep in enumerate(reps) if ans and same(ans, rep)), None)
        if hit is None:
            reps.append(ans)
            hit = len(reps) - 1
        ids.append(hit)
    return ids


def pick_provisional(answers: Sequence[str], same: Callable[[str, str], bool]) -> int:
    """Index of the answer the workflow would return now: first member of the largest non-empty group."""
    ids = cluster(answers, same)
    best, best_size = 0, -1
    for idx, (ans, cid) in enumerate(zip(answers, ids)):
        size = ids.count(cid) if ans else 0
        if size > best_size:
            best, best_size = idx, size
    return best


def build_features(
    *,
    dp_name: str,
    answers: Sequence[str],
    provisional: str,
    history: Sequence[str],
    same: Callable[[str, str], bool],
    evidence: Dict[str, float],
    question_len: int,
    last_out_tokens: float,
) -> Dict[str, float]:
    """history = provisional answers at the earlier decision points of this task, oldest first."""
    feats: Dict[str, float] = {name: 0.0 for name in ALL_FEATURES}
    idx = DP_NAMES.index(dp_name)
    feats["dp_frac"] = idx / (len(DP_NAMES) - 1)
    feats[f"dp_{dp_name}"] = 1.0

    ids = cluster(answers, same)
    sizes = [ids.count(c) for c in ids]
    n = max(1, len(answers))
    feats["n_cands"] = float(len(answers))
    feats["agree_frac"] = max(sizes) / n if sizes else 0.0
    feats["unanimous"] = 1.0 if len(answers) > 1 and len(set(ids)) == 1 and all(answers) else 0.0
    feats["prov_in_majority"] = 1.0 if provisional and any(a and same(a, provisional) and s == max(sizes) for a, s in zip(answers, sizes)) else 0.0

    if history:
        feats["has_prev"] = 1.0
        feats["same_as_prev"] = 1.0 if provisional and same(provisional, history[-1]) else 0.0
        feats["same_as_first"] = 1.0 if provisional and same(provisional, history[0]) else 0.0
        chain = list(history) + [provisional]
        flips = sum(0 if (chain[i] and same(chain[i], chain[i - 1])) else 1 for i in range(1, len(chain)))
        feats["change_rate"] = flips / (len(chain) - 1)
        streak = 0
        for i in range(len(chain) - 1, 0, -1):
            if chain[i] and same(chain[i], chain[i - 1]):
                streak += 1
            else:
                break
        feats["stable_streak"] = streak / (len(DP_NAMES) - 1)

    feats["ans_len_log"] = math.log1p(len(provisional or ""))
    feats["q_len_log"] = math.log1p(max(0, int(question_len)))
    feats["out_tok_log"] = math.log1p(max(0.0, float(last_out_tokens)))

    feats["parsed"] = float(evidence.get("parsed", 1.0 if provisional else 0.0))
    if "check_all_pass" in evidence:
        feats["has_check"] = 1.0
        feats["check_pass_frac"] = float(evidence.get("check_pass_frac", 0.0))
        feats["check_all_pass"] = float(evidence["check_all_pass"])
    if "exc_frac" in evidence:
        feats["has_exc"] = 1.0
        feats["exc_frac"] = float(evidence["exc_frac"])
    return feats