"""Estimates of the average effect of training on the people who were trained."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import COVARIATES, Study

Estimator = Callable[[Study], float]
PENALTY = 1e-4


def difference_in_means(study: Study) -> float:
    return float(study.y[study.treated].mean() - study.y[~study.treated].mean())


def regression(study: Study) -> float:
    """Fit earnings on covariates among the untrained, then predict for the trained."""
    design = np.column_stack([np.ones(len(study.y)), study.x])
    control = ~study.treated
    coefficients, *_ = np.linalg.lstsq(design[control], study.y[control], rcond=None)
    return float((study.y[study.treated] - design[study.treated] @ coefficients).mean())


def propensity_features(study: Study) -> np.ndarray:
    """Covariates, squared age and education, and zero-earnings flags, standardised.

    This follows the kind of specification Dehejia and Wahba used. It was fixed
    before seeing results.
    """
    column = {name: study.x[:, i] for i, name in enumerate(COVARIATES)}
    features = np.column_stack(
        [study.x, column["age"] ** 2, column["educ"] ** 2, column["re74"] == 0, column["re75"] == 0]
    )
    return StandardScaler().fit_transform(features)


def propensity(study: Study) -> np.ndarray:
    """Probability of being trained."""
    features = propensity_features(study)
    model = LogisticRegression(alpha=PENALTY, solver="newton-cholesky", max_iter=200)
    return model.fit(features, study.treated).predict_proba(features)[:, 1]


def att_weights(study: Study) -> np.ndarray:
    """Weight the untrained so that they resemble the trained."""
    p = propensity(study)
    return np.where(study.treated, 1.0, p / (1 - p))


def weighting(study: Study) -> float:
    w, control = att_weights(study), ~study.treated
    return float(
        study.y[study.treated].mean() - np.average(study.y[control], weights=w[control])
    )


def bootstrap(study: Study, estimator: Estimator, draws: int = 500, seed: int = 0) -> np.ndarray:
    """Re-estimate on resampled people, keeping both group sizes fixed."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(study.treated), np.flatnonzero(~study.treated)]
    estimates = np.empty(draws)
    for i in range(draws):
        rows = np.concatenate([rng.choice(g, len(g)) for g in groups])
        estimates[i] = estimator(Study(study.x[rows], study.treated[rows], study.y[rows]))
    return estimates
