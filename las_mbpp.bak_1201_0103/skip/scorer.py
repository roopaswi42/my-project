"""Change scorer: P(the rest of the workflow changes the answer). Lower = safer to exit."""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence


class ChangeScorer:
    """Logistic regression stored as JSON, with pure-Python inference."""

    def __init__(self, *, feature_names: Sequence[str], mean: Sequence[float], std: Sequence[float],
                 coef: Sequence[float], intercept: float, threshold_grid: Sequence[float],
                 meta: Dict[str, Any] | None = None) -> None:
        self.feature_names = list(feature_names)
        self.mean = [float(v) for v in mean]
        self.std = [float(v) if float(v) > 1e-12 else 1.0 for v in std]
        self.coef = [float(v) for v in coef]
        self.intercept = float(intercept)
        self.threshold_grid = sorted(float(v) for v in threshold_grid)
        self.meta = dict(meta or {})

    def predict(self, feats: Dict[str, float]) -> float:
        z = self.intercept
        for name, mu, sd, w in zip(self.feature_names, self.mean, self.std, self.coef):
            z += w * ((float(feats.get(name, 0.0)) - mu) / sd)
        return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"kind": "logistic", "feature_names": self.feature_names, "mean": self.mean, "std": self.std,
                "coef": self.coef, "intercept": self.intercept, "threshold_grid": self.threshold_grid, "meta": self.meta}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TreeScorer:
    """Wrapper around a fitted scikit-learn classifier (used for the boosted-trees ablation)."""

    def __init__(self, *, model: Any, feature_names: Sequence[str], threshold_grid: Sequence[float],
                 meta: Dict[str, Any] | None = None) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.threshold_grid = sorted(float(v) for v in threshold_grid)
        self.meta = dict(meta or {})

    def predict(self, feats: Dict[str, float]) -> float:
        row = [[float(feats.get(name, 0.0)) for name in self.feature_names]]
        return float(self.model.predict_proba(row)[0][1])

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"kind": "gbt", "model": self.model, "feature_names": self.feature_names,
                         "threshold_grid": self.threshold_grid, "meta": self.meta}, fh)


def load_scorer(path: Path) -> Any:
    path = Path(path)
    if path.suffix == ".pkl":
        with path.open("rb") as fh:
            data = pickle.load(fh)  # noqa: S301 - a file this project wrote itself
        data.pop("kind", None)
        return TreeScorer(**data)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("kind", None)
    return ChangeScorer(**data)