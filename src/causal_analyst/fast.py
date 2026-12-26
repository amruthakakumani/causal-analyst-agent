"""The same three estimators, reworked to resample a study thousands of times.

A resample is stored as how often each person was picked. That avoids copying
the data, and lets each propensity fit start from the full-sample answer.
Tests check that the numbers match estimators.py.
"""

from __future__ import annotations

import numpy as np

from .estimators import PENALTY

METHODS = ("naive", "regression", "weighting")


def fit_logistic(
    features: np.ndarray, target: np.ndarray, counts: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """Newton's method for the penalised logistic regression in estimators.propensity.

    The last coefficient is the intercept, which is not penalised. scikit-learn
    adds the penalty to the summed error, so it is divided by the number of
    people here, where the error is averaged.
    """
    beta, total = start.copy(), counts.sum()
    penalty = np.full(len(beta), PENALTY / total)
    penalty[-1] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(features @ beta)))
        gradient = features.T @ (counts * (p - target)) / total + penalty * beta
        curvature = features.T @ (features * (counts * p * (1 - p))[:, None]) / total
        step = np.linalg.solve(curvature + np.diag(penalty), gradient)
        beta -= step
        if np.abs(step).max() < 1e-6:
            return beta
    raise RuntimeError("the propensity model did not converge")


class FastStudy:
    """One study with several outcome columns, ready to be resampled."""

    def __init__(self, x: np.ndarray, features: np.ndarray, treated: np.ndarray, y: np.ndarray):
        ones = np.ones((len(x), 1))
        scale = x.std(axis=0)
        self._design = np.hstack([(x - x.mean(axis=0)) / np.where(scale > 0, scale, 1), ones])
        self._features = np.hstack([features, ones])
        self._treated, self._y = treated, y
        self._start = np.zeros(self._features.shape[1])
        self._start = fit_logistic(self._features, treated, np.ones(len(x)), self._start)

    def estimates(self, counts: np.ndarray) -> np.ndarray:
        """Effects for one resample: a row per method, a column per outcome."""
        t, y = self._treated, self._y
        trained = counts * t
        control = counts * ~t
        trained_mean = trained @ y / trained.sum()

        weighted = self._design * control[:, None]
        fit = np.linalg.lstsq(weighted.T @ self._design, weighted.T @ y, rcond=None)[0]
        predicted = (trained @ self._design / trained.sum()) @ fit

        beta = fit_logistic(self._features, t, counts, self._start)
        odds = control * np.exp(self._features @ beta)
        return np.array(
            [
                trained_mean - control @ y / control.sum(),
                trained_mean - predicted,
                trained_mean - odds @ y / odds.sum(),
            ]
        )

    def bootstrap(self, draws: int, rng: np.random.Generator) -> np.ndarray:
        """Resample trained and untrained people separately, as estimators.bootstrap does."""
        groups = [np.flatnonzero(self._treated), np.flatnonzero(~self._treated)]
        results = []
        for _ in range(draws):
            rows = np.concatenate([rng.choice(g, len(g)) for g in groups])
            results.append(self.estimates(np.bincount(rows, minlength=len(self._treated))))
        return np.array(results)
