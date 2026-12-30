"""What happens when the propensity model is too simple? Simulated studies with a known effect.

Follows the second half of docs/specifications-plan.md. Training depends on
pairs of covariates, so only the "every pair" model is right. The true effect is 0.

    python -m causal_analyst.model_reliability           # about 35 minutes on 4 cores
    python -m causal_analyst.model_reliability --saved   # seconds, from the saved studies
"""

from __future__ import annotations

import os

# One thread per process: the processes already use every core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from .data import Study, load
from .diagnostics import effective_sample_size, worst_imbalance
from .fast import WeightedModel, resamples
from .simulate import PAIR_WORLDS, Population, build_pair_population, draw_study
from .specifications import MODELS, features

RIGHT_MODEL = "every pair"
STUDIES_PATH = Path("results/model_reliability_studies.json")


def effects(weights: np.ndarray, treated: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weighted difference between the groups, one number per world."""
    w, t = weights, treated
    return w[t] @ y[t] / w[t].sum() - w[~t] @ y[~t] / w[~t].sum()


def one_study(population: Population, draws: int, seed: int) -> dict:
    """Every model on one simulated study, all with the same resampled people.

    A model that cannot be fitted is recorded as None, so failures are counted, not hidden.
    """
    treated, y = draw_study(population, np.random.default_rng(seed))
    study = Study(population.x, treated, y[:, 0])
    result = {}
    for name in MODELS:
        try:
            model = WeightedModel(features(name, population.x), treated)
            weights = model.weights()
            draws_found = [
                effects(model.weights(counts), treated, y)
                for counts in resamples(treated, draws, seed)
            ]
        except (RuntimeError, np.linalg.LinAlgError):
            result[name] = None
            continue
        low, high = np.quantile(draws_found, [0.025, 0.975], axis=0)
        result[name] = {
            "effect": effects(weights, treated, y).round(1).tolist(),
            "low": low.round(1).tolist(),
            "high": high.round(1).tolist(),
            "worst_imbalance": round(worst_imbalance(study, weights)[1], 4),
            "effective_controls": round(effective_sample_size(weights[~treated]), 1),
        }
    return result


def summarise(studies: list[dict]) -> dict:
    """Bias, coverage, typical error and interval width for each world and model."""
    report: dict = {world: {} for world in PAIR_WORLDS}
    for name in MODELS:
        fitted = [s[name] for s in studies if s[name] is not None]
        for w, world in enumerate(PAIR_WORLDS):
            effect, low, high = (
                np.array([f[key][w] for f in fitted]) for key in ("effect", "low", "high")
            )
            covered = (low <= 0) & (0 <= high)
            count = len(fitted)
            report[world][name] = {
                "bias": round(float(effect.mean())),
                "bias_simulation_error": round(float(effect.std(ddof=1) / np.sqrt(count))),
                "typical_error": round(float(np.sqrt((effect**2).mean()))),
                "coverage": round(float(covered.mean()), 4),
                "average_interval_width": round(float((high - low).mean())),
                "could_not_be_fitted": len(studies) - count,
            }
    return report


def extra_error(studies: list[dict], draws: int = 5000, seed: int = 0) -> dict:
    """Exploratory: each model's typical error minus the right model's, on the same studies."""
    both = [s for s in studies if None not in s.values()]
    picks = np.random.default_rng(seed).integers(0, len(both), (draws, len(both)))

    def typical(values: np.ndarray) -> np.ndarray:
        return np.sqrt((values**2).mean(axis=-1))

    report: dict = {world: {} for world in PAIR_WORLDS}
    for w, world in enumerate(PAIR_WORLDS):
        right = np.array([s[RIGHT_MODEL]["effect"][w] for s in both])
        for name in MODELS:
            if name == RIGHT_MODEL:
                continue
            own = np.array([s[name]["effect"][w] for s in both])
            low, high = np.quantile(typical(own[picks]) - typical(right[picks]), [0.025, 0.975])
            report[world][name] = {
                "difference": round(float(typical(own) - typical(right))),
                "ci95": [round(float(low)), round(float(high))],
            }
    return report


def run(population: Population, studies: int, draws: int) -> list[dict]:
    results, start = [], time.time()
    with ProcessPoolExecutor() as pool:
        for result in pool.map(one_study, repeat(population), repeat(draws), range(studies)):
            results.append(result)
            if len(results) % 40 == 0:
                print(f"{time.time() - start:5.0f}s  {len(results)} studies", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=int, default=400)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("results/model_reliability.json"))
    parser.add_argument("--saved", action="store_true", help="summarise the saved studies again")
    args = parser.parse_args()
    if args.saved:
        studies = json.loads(STUDIES_PATH.read_text())
    else:
        studies = run(build_pair_population(load()[1]), args.studies, args.draws)
        STUDIES_PATH.write_text(json.dumps(studies, separators=(",", ":")) + "\n")
    report = {
        "studies": len(studies),
        "worlds": summarise(studies),
        "exploratory_typical_error_minus_every_pair": extra_error(studies),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
