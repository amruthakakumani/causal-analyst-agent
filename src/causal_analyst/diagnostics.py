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
