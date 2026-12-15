"""Anytime-valid certification of exit thresholds without gold labels.

For every candidate threshold tau_j we test
    H0_j:  P(controller's answer != full-workflow answer | controller with tau_j stops early) >= alpha
with a betting process (wealth starts at 1). A threshold is certified when its wealth reaches J / delta,
where J is the number of thresholds. By Ville's inequality and a union bound, the chance that ANY
threshold with true risk >= alpha is ever certified is at most delta, at any stopping time.

Evidence comes only from tasks whose full workflow was observed:
  * the deployed controller did not stop early (so the full workflow ran anyway): observed with probability 1
  * the deployed controller stopped early and the random audit fired:             observed with probability audit_prob
Each observation is weighted by 1 / probability, which keeps the bet fair.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence


class ExitCertifier:
    def __init__(self, grid: Sequence[float], *, alpha: float = 0.05, delta: float = 0.05, audit_prob: float = 0.2,
                 bet_frac: float = 0.5, drift_window: int = 200, drift_min_n: int = 40,
                 state_path: Optional[Path] = None) -> None:
        if not 0.0 < alpha < 1.0 or not 0.0 < delta < 1.0:
            raise ValueError("alpha and delta must be in (0, 1)")
        if not 0.0 < audit_prob <= 1.0 or not 0.0 < bet_frac < 1.0:
            raise ValueError("audit_prob must be in (0, 1] and bet_frac in (0, 1)")
        self.grid: List[float] = sorted(float(g) for g in grid)
        self.alpha, self.delta = float(alpha), float(delta)
        self.audit_prob, self.bet_frac = float(audit_prob), float(bet_frac)
        self.log_wealth = [0.0] * len(self.grid)
        self.n_obs = [0] * len(self.grid)
        self.n_changed = [0] * len(self.grid)
        self.certified = [False] * len(self.grid)
        self.resets = 0
        self.drift_window, self.drift_min_n = int(drift_window), int(drift_min_n)
        self._drift: Deque[int] = deque(maxlen=max(1, self.drift_window))
        self._state_path = Path(state_path) if state_path else None
        if self._state_path and self._state_path.exists():
            self._load()

    def deployed(self) -> Optional[float]:
        """The threshold in use: the largest certified one, or None (= never stop early)."""
        taus = [g for g, ok in zip(self.grid, self.certified) if ok]
        return max(taus) if taus else None

    def update(self, outcomes: Sequence[Optional[bool]], *, deployed_tau: Optional[float], deployed_early: bool) -> None:
        """Feed ONE task whose full workflow was observed.

        outcomes[j]   : None  = the controller with grid[j] would not stop early on this task
                        False = it stops early and its answer equals the full-workflow answer
                        True  = it stops early and its answer differs
        deployed_tau  : the threshold that was in use when this task started (None = none yet)
        deployed_early: whether the controller in use stopped early on this task
        """
        if len(outcomes) != len(self.grid):
            raise ValueError("one outcome per grid threshold is required")
        p_obs = self.audit_prob if deployed_early else 1.0
        p_min = self.audit_prob if deployed_tau is not None else 1.0
        lam = self.bet_frac * p_min / (1.0 - self.alpha)  # keeps every factor 1 + lam * x strictly positive
        target = math.log(len(self.grid) / self.delta)
        for j, changed in enumerate(outcomes):
            if changed is None:
                continue
            x = (self.alpha - (1.0 if changed else 0.0)) / p_obs
            self.log_wealth[j] += math.log1p(lam * x)
            self.n_obs[j] += 1
            self.n_changed[j] += int(bool(changed))
            if self.log_wealth[j] >= target:
                self.certified[j] = True
        if deployed_early and deployed_tau is not None and self.drift_window > 0:
            j_dep = min(range(len(self.grid)), key=lambda j: abs(self.grid[j] - deployed_tau))
            if outcomes[j_dep] is not None:
                self._drift.append(int(bool(outcomes[j_dep])))
                self._check_drift()
        self._save()

    def _check_drift(self) -> None:
        """Safety net after certification: if recent audited exits change too often, start over."""
        n = len(self._drift)
        if n < self.drift_min_n:
            return
        lower = sum(self._drift) / n - math.sqrt(math.log(1.0 / self.delta) / (2.0 * n))
        if lower > self.alpha:
            self.log_wealth = [0.0] * len(self.grid)
            self.certified = [False] * len(self.grid)
            self._drift.clear()
            self.resets += 1

    def state(self) -> Dict[str, Any]:
        return {"grid": self.grid, "alpha": self.alpha, "delta": self.delta, "audit_prob": self.audit_prob,
                "bet_frac": self.bet_frac, "log_wealth": self.log_wealth, "n_obs": self.n_obs,
                "n_changed": self.n_changed, "certified": self.certified, "resets": self.resets,
                "drift": list(self._drift), "deployed_tau": self.deployed()}

    def _save(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state(), indent=2), encoding="utf-8")
        tmp.replace(self._state_path)

    def _load(self) -> None:
        data = json.loads(self._state_path.read_text(encoding="utf-8"))
        if [float(g) for g in data.get("grid", [])] != self.grid:
            raise ValueError("certifier state was created with a different threshold grid")
        self.log_wealth = [float(v) for v in data["log_wealth"]]
        self.n_obs = [int(v) for v in data["n_obs"]]
        self.n_changed = [int(v) for v in data["n_changed"]]
        self.certified = [bool(v) for v in data["certified"]]
        self.resets = int(data.get("resets", 0))
        self._drift.extend(int(v) for v in data.get("drift", []))