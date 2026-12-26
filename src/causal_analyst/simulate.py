"""Simulated studies with a known effect, built on the real covariates.

Follows docs/simulation-plan.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import COVARIATES, Study
from .estimators import propensity, propensity_features

WORLDS = ("straight", "curved")


@dataclass(frozen=True)
class Population:
    x: np.ndarray
    chance: np.ndarray  # each person's probability of being trained
    expected: np.ndarray  # predicted untrained earnings, one column per world
    errors: tuple[np.ndarray, ...]  # real prediction errors to draw from, per world


def build_population(study: Study) -> Population:
    """Learn who gets trained and what people earn untrained, from a real study."""
    ones = np.ones((len(study.y), 1))
    past = study.x[:, [COVARIATES.index("re74"), COVARIATES.index("re75")]] / 10_000
    straight = np.hstack([ones, study.x])
    curved = np.hstack([ones, propensity_features(study), past**2])

    control = ~study.treated
    expected, errors = [], []
    for design in (straight, curved):
        fit, *_ = np.linalg.lstsq(design[control], study.y[control], rcond=None)
        expected.append(design @ fit)
        errors.append(study.y[control] - design[control] @ fit)
    return Population(study.x, propensity(study), np.column_stack(expected), tuple(errors))


def draw_study(
    population: Population, rng: np.random.Generator, effect: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """One simulated study: (who is trained, earnings with one column per world)."""
    treated = rng.random(len(population.x)) < population.chance
    noise = np.column_stack([rng.choice(e, len(treated)) for e in population.errors])
    return treated, population.expected + noise + effect * treated[:, None]
