"""How far does the answer move when the propensity model changes?

Follows docs/specifications-plan.md. The model is chosen before any effect is worked out.

    python -m causal_analyst.compare_models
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
from .diagnostics import choose_model, effective_sample_size, worst_imbalance
from .estimators import difference_in_means
from .fast import WeightedModel
from .specifications import MODELS, features

REFERENCE = "published"


def judge_balance(study: Study, model: str) -> dict:
    """Everything the choice may use. Earnings in 1978 are not touched."""
    weights = WeightedModel(features(model, study.x), study.treated).weights()
    item, size = worst_imbalance(study, weights)
    return {
        "worst_imbalance": round(size, 4),
        "worst_item": item,
        "effective_controls": round(effective_sample_size(weights[~study.treated]), 1),
    }


def estimate(study: Study, model: str, draws: int, seed: int) -> tuple[float, np.ndarray]:
    weighted = WeightedModel(features(model, study.x), study.treated)
    return weighted.effect(study.y), weighted.bootstrap(study.y, draws, seed)


def interval(values: np.ndarray) -> list[int]:
    return [round(float(v)) for v in np.quantile(values, [0.025, 0.975])]


def run(observational: Study, benchmark: float, draws: int = 500, seed: int = 0) -> dict:
    balance = {model: judge_balance(observational, model) for model in MODELS}
    chosen = choose_model(balance)

    with ProcessPoolExecutor() as pool:
        jobs = pool.map(estimate, repeat(observational), MODELS, repeat(draws), repeat(seed))
        results = dict(zip(MODELS, jobs, strict=True))
    reference, reference_draws = results[REFERENCE]
    return {
        "chosen_by_balance": chosen,
        "resamples": draws,
        "models": {
            model: {
                **balance[model],
                "effect": round(effect),
                "ci95": interval(own_draws),
                "minus_published": round(effect - reference),
                "minus_published_ci95": interval(own_draws - reference_draws),
                "distance_from_experiment": round(effect - benchmark),
            }
            for model, (effect, own_draws) in results.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("results/models.json"))
    args = parser.parse_args()
    experiment, observational = load()
    report = run(observational, difference_in_means(experiment), args.draws)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
