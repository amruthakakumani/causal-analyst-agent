"""Simulated studies with a known effect, built on the real covariates.

Follows docs/simulation-plan.md, and docs/specifications-plan.md for the studies
where training depends on pairs of covariates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import COVARIATES, Study
from .estimators import propensity, propensity_features
from .fast import WeightedModel
from .specifications import features

WORLDS = ("straight", "curved")
PAIR_WORLDS = (*WORLDS, "pairs")


@dataclass(frozen=True)
class Population:
    x: np.ndarray
    chance: np.ndarray  # each person's probability of being trained
    expected: np.ndarray  # predicted untrained earnings, one column per world
    errors: tuple[np.ndarray, ...]  # real prediction errors to draw from, per world


def _earnings_design(study: Study, world: str) -> np.ndarray:
    """What predicts untrained earnings in this world."""
    ones = np.ones((len(study.y), 1))
    if world == "straight":
        return np.hstack([ones, study.x])
    if world == "curved":
        past = study.x[:, [COVARIATES.index("re74"), COVARIATES.index("re75")]] / 10_000
        return np.hstack([ones, propensity_features(study), past**2])
    return np.hstack([ones, features("every pair", study.x)])


def _population(study: Study, chance: np.ndarray, worlds: tuple[str, ...]) -> Population:
    control = ~study.treated
    expected, errors = [], []
    for world in worlds:
        design = _earnings_design(study, world)
        fit, *_ = np.linalg.lstsq(design[control], study.y[control], rcond=None)
        expected.append(design @ fit)
        errors.append(study.y[control] - design[control] @ fit)
    return Population(study.x, chance, np.column_stack(expected), tuple(errors))


def build_population(study: Study) -> Population:
    """Learn who gets trained and what people earn untrained, from a real study."""
    return _population(study, propensity(study), WORLDS)


def build_pair_population(study: Study) -> Population:
    """The same, but training follows the "every pair" model, so simpler models are wrong."""
    chance = WeightedModel(features("every pair", study.x), study.treated).chance()
    return _population(study, chance, PAIR_WORLDS)


def draw_study(
    population: Population, rng: np.random.Generator, effect: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """One simulated study: (who is trained, earnings with one column per world)."""
    treated = rng.random(len(population.x)) < population.chance
    noise = np.column_stack([rng.choice(e, len(treated)) for e in population.errors])
    return treated, population.expected + noise + effect * treated[:, None]
