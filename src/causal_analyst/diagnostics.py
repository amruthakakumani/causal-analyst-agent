"""Checks on whether the comparison group is a fair one."""

from __future__ import annotations

import numpy as np

from .data import COVARIATES, Study


def balance(study: Study, weights: np.ndarray | None = None) -> dict[str, float]:
    """Standardised mean differences. Beyond 0.1 either way is a common warning sign."""
    w = np.ones(len(study.y)) if weights is None else weights
    t, c = study.treated, ~study.treated
    gap = np.average(study.x[t], axis=0, weights=w[t]) - np.average(study.x[c], axis=0, weights=w[c])
    return dict(zip(COVARIATES, (gap / study.x[t].std(axis=0, ddof=1)).tolist(), strict=True))


def effective_sample_size(weights: np.ndarray) -> float:
    """How many equally weighted people the weighted group is worth."""
    return float(weights.sum() ** 2 / (weights**2).sum())


def checklist(x: np.ndarray) -> dict[str, np.ndarray]:
    """What every propensity model is judged on, whatever the model itself includes."""
    column = {name: x[:, i] for i, name in enumerate(COVARIATES)}
    squares = {f"{name} squared": column[name] ** 2 for name in ("age", "educ", "re74", "re75")}
    zeros = {f"{name} is zero": (column[name] == 0).astype(float) for name in ("re74", "re75")}
    return column | squares | zeros


def worst_imbalance(study: Study, weights: np.ndarray) -> tuple[str, float]:
    """The checklist item that differs most between the groups, and by how much."""
    t, c = study.treated, ~study.treated
    gaps = {}
    for name, values in checklist(study.x).items():
        spread = values[t].std(ddof=1)
        gap = abs(values[t].mean() - np.average(values[c], weights=weights[c]))
        # If the trained are all alike on this item, report the plain difference.
        gaps[name] = gap / spread if spread > 0 else gap
    worst = max(gaps, key=gaps.__getitem__)
    return worst, float(gaps[worst])


def choose_model(scores: dict[str, dict], minimum_people: float = 30) -> str:
    """Best balance wins, among models resting on enough people. Never sees earnings in 1978."""
    allowed = {n: s for n, s in scores.items() if s["effective_controls"] >= minimum_people}
    if not allowed:
        raise ValueError("every model rests on too few people")
    return min(allowed, key=lambda name: allowed[name]["worst_imbalance"])
