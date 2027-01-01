"""Does a method find an "effect" of training on earnings from before the training?

Follows docs/placebo-plan.md. The true answer is zero, so anything else is a
difference between the groups that the method failed to remove.

    python -m causal_analyst.placebo    # about 25 seconds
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

from .compare_models import interval, judge_balance
from .data import COVARIATES, Study, load
from .diagnostics import choose_model
from .estimators import bootstrap, difference_in_means, regression
from .fast import WeightedModel
from .specifications import MODELS, features

OUTCOME = COVARIATES.index("re75")
LIMIT = 900  # dollars: half the experiment's estimate, fixed in the plan
SIMPLE = {"naive": difference_in_means, "regression": regression}


def placebo_study(study: Study) -> Study:
    """Earnings in 1975 become the outcome and are blanked out of the covariates.

    A constant column carries no information, so every model keeps its form but
    cannot use 1975 earnings.
    """
    x = study.x.copy()
    x[:, OUTCOME] = 0
    return Study(x, study.treated, study.x[:, OUTCOME].copy())


def verdict(draws: np.ndarray, limit: float = LIMIT) -> str:
    """Fails if clearly not zero, passes if clearly small, otherwise there is no answer."""
    low, high = np.quantile(draws, [0.025, 0.975])
    if low > 0 or high < 0:
        return "fails"
    low, high = np.quantile(draws, [0.05, 0.95])
    return "passes" if -limit < low and high < limit else "cannot tell"


def estimate(study: Study, method: str, draws: int, seed: int) -> tuple[float, np.ndarray]:
    """The effect and its resamples. The same seed gives every method the same people."""
    if method in SIMPLE:
        return SIMPLE[method](study), bootstrap(study, SIMPLE[method], draws, seed)
    model = WeightedModel(features(method, study.x), study.treated)
    return model.effect(study.y), model.bootstrap(study.y, draws, seed)


def describe(effect: float, draws: np.ndarray) -> dict:
    return {
        "effect": round(effect),
        "ci95": interval(draws),
        "ci90": [round(float(v)) for v in np.quantile(draws, [0.05, 0.95])],
        "verdict": verdict(draws),
    }


def run(experiment: Study, observational: Study, draws: int = 500, seed: int = 0) -> dict:
    random_groups, survey = placebo_study(experiment), placebo_study(observational)
    balance = {model: judge_balance(survey, model) for model in MODELS}
    methods = [*SIMPLE, *MODELS]
    with ProcessPoolExecutor() as pool:
        jobs = pool.map(estimate, repeat(survey), methods, repeat(draws), repeat(seed))
        results = dict(zip(methods, jobs, strict=True))
    return {
        "outcome": "earnings in 1975, before the training",
        "true_effect": 0,
        "limit": LIMIT,
        "resamples": draws,
        "experiment": describe(*estimate(random_groups, "naive", draws, seed)),
        "chosen_by_balance": choose_model(balance),
        "methods": {m: describe(*results[m]) | balance.get(m, {}) for m in methods},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("results/placebo.json"))
    args = parser.parse_args()
    report = run(*load(), args.draws)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
