"""Five propensity models, fixed in docs/specifications-plan.md before any was compared."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .data import COVARIATES

EARNINGS = ("re74", "re75")
SQUARED = ("age", "educ")


def _column(x: np.ndarray, name: str) -> np.ndarray:
    return x[:, COVARIATES.index(name)]


def no_earnings_history(x: np.ndarray) -> list[np.ndarray]:
    return [_column(x, name) for name in COVARIATES if name not in EARNINGS]


def simple(x: np.ndarray) -> list[np.ndarray]:
    return [_column(x, name) for name in COVARIATES]


def published(x: np.ndarray) -> list[np.ndarray]:
    squares = [_column(x, name) ** 2 for name in SQUARED]
    return simple(x) + squares + [_column(x, name) == 0 for name in EARNINGS]


def curved_earnings(x: np.ndarray) -> list[np.ndarray]:
    return published(x) + [_column(x, name) ** 2 for name in EARNINGS]


def every_pair(x: np.ndarray) -> list[np.ndarray]:
    pairs = combinations(COVARIATES, 2)
    return curved_earnings(x) + [_column(x, a) * _column(x, b) for a, b in pairs]


MODELS = {
    "no earnings history": no_earnings_history,
    "simple": simple,
    "published": published,
    "curved earnings": curved_earnings,
    "every pair": every_pair,
}


def features(model: str, x: np.ndarray) -> np.ndarray:
    """The model's columns, each scaled to mean 0 and spread 1.

    A column that never varies, such as the product of two groups nobody shares,
    becomes all zeros and has no influence.
    """
    columns = np.column_stack(MODELS[model](x)).astype(float)
    spread = columns.std(axis=0)
    return (columns - columns.mean(axis=0)) / np.where(spread > 0, spread, 1)
