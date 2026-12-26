"""How often do the intervals hold the truth? Run many simulated studies and count.

    python -m causal_analyst.reliability
"""

from __future__ import annotations

import os

# One thread per process: the processes already use every core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from .data import Study, load
from .estimators import propensity_features
from .fast import METHODS, FastStudy
from .simulate import WORLDS, Population, build_population, draw_study

EXPERIMENT_EFFECT = 1794  # the randomised estimate, used only to work out power


def one_study(population: Population, features: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """Estimate, lower and upper limit for every method and world. The true effect is 0."""
    rng = np.random.default_rng(seed)
    treated, y = draw_study(population, rng)
    study = FastStudy(population.x, features, treated, y)
    low, high = np.quantile(study.bootstrap(draws, rng), [0.025, 0.975], axis=0)
    return np.array([study.estimates(np.ones(len(treated))), low, high])


def summarise(results: np.ndarray, effect: float = EXPERIMENT_EFFECT) -> dict:
    """results has shape (studies, 3, methods, worlds), from studies with no true effect."""
    estimate, low, high = np.moveaxis(results, 1, 0)
    covered = (low <= 0) & (0 <= high)
    detected = (low + effect > 0) | (high + effect < 0)
    return {
        world: {
            method: {
                "bias": round(float(estimate[:, m, w].mean())),
                "bias_simulation_error": round(
                    float(estimate[:, m, w].std(ddof=1) / np.sqrt(len(estimate)))
                ),
                "typical_error": round(float(np.sqrt((estimate[:, m, w] ** 2).mean()))),
                "coverage": round(float(covered[:, m, w].mean()), 4),
                "power": round(float(detected[:, m, w].mean()), 4),
                "average_interval_width": round(float((high - low)[:, m, w].mean())),
            }
            for m, method in enumerate(METHODS)
        }
        for w, world in enumerate(WORLDS)
    }


def run(study: Study, studies: int, draws: int, first_seed: int = 0) -> dict:
    population, features = build_population(study), propensity_features(study)
    seeds = range(first_seed, first_seed + studies)
    with ProcessPoolExecutor() as pool:
        jobs = pool.map(one_study, repeat(population), repeat(features), repeat(draws), seeds)
        results = np.array(list(jobs))
    return {"studies": studies, "resamples": draws, "worlds": summarise(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=int, default=400)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/reliability.json"))
    args = parser.parse_args()
    _, observational = load()
    report = run(observational, args.studies, args.draws, args.first_seed)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
