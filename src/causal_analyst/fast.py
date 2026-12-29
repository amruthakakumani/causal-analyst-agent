"""The same three estimators, reworked to resample a study thousands of times.

A resample is stored as how often each person was picked. That avoids copying
the data, and lets each propensity fit start from the full-sample answer.
Tests check that the numbers match estimators.py.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.special import expit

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

    def loss(candidate: np.ndarray) -> float:
        score = features @ candidate
        errors = np.logaddexp(0, score) - target * score
        return float(counts @ errors / total + penalty @ candidate**2 / 2)

    current = loss(beta)
    for _ in range(200):
        p = expit(features @ beta)
        gradient = features.T @ (counts * (p - target)) / total + penalty * beta
        curvature = features.T @ (features * (counts * p * (1 - p))[:, None]) / total
        step = np.linalg.solve(curvature + np.diag(penalty), gradient)
        # `gradient @ step` is about twice the improvement still available.
        if np.abs(step).max() < 1e-6 or gradient @ step < 1e-14:
            return beta - step
        # A full step can overshoot in a large model, so halve it until it helps.
        size = 1.0
        while (following := loss(beta - size * step)) > current and size > 1e-6:
            size /= 2
        beta, current = beta - size * step, following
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


def resamples(treated: np.ndarray, draws: int, seed: int) -> Iterator[np.ndarray]:
    """How often each person is picked, resampling trained and untrained separately."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(treated), np.flatnonzero(~treated)]
    for _ in range(draws):
        rows = np.concatenate([rng.choice(g, len(g)) for g in groups])
        yield np.bincount(rows, minlength=len(treated))


class WeightedModel:
    """Weighting with one propensity model."""

    def __init__(self, features: np.ndarray, treated: np.ndarray):
        self._features = np.hstack([features, np.ones((len(features), 1))])
        self._treated = treated
        self._start = np.zeros(self._features.shape[1])
        self._start = fit_logistic(self._features, treated, np.ones(len(treated)), self._start)

    def chance(self) -> np.ndarray:
        """Each person's fitted probability of being trained."""
        return expit(self._features @ self._start)

    def weights(self, counts: np.ndarray | None = None) -> np.ndarray:
        """Trained people keep their count. Untrained people are weighted to resemble them."""
        counts = np.ones(len(self._treated)) if counts is None else counts
        beta = fit_logistic(self._features, self._treated, counts, self._start)
        return counts * np.where(self._treated, 1.0, np.exp(self._features @ beta))

    def effect(self, y: np.ndarray, counts: np.ndarray | None = None) -> float:
        w, t = self.weights(counts), self._treated
        return float(np.average(y[t], weights=w[t]) - np.average(y[~t], weights=w[~t]))

    def bootstrap(self, y: np.ndarray, draws: int, seed: int) -> np.ndarray:
        """Same seed, same resamples, so two models can be compared pair by pair."""
        return np.array([self.effect(y, c) for c in resamples(self._treated, draws, seed)])
