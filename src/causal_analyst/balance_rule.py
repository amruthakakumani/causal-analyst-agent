"""Is "pick the best-balanced model" a good rule? Tested on the saved simulated studies.

Follows docs/balance-rule-plan.md. The true effect is 0, so an estimate is its own error.

    python -m causal_analyst.balance_rule    # seconds
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .diagnostics import choose_model
from .model_reliability import STUDIES_PATH
from .simulate import PAIR_WORLDS
from .specifications import MODELS

DEFENSIBLE = [name for name in MODELS if name != "no earnings history"]
MAIN_WORLD = "pairs"


def picks(studies: list[dict]) -> list[str | None]:
    """The rule's choice in each study, or None where no model rests on enough people."""
    chosen: list[str | None] = []
    for study in studies:
        try:
            chosen.append(choose_model({n: s for n, s in study.items() if s is not None}))
        except ValueError:
            chosen.append(None)
    return chosen


def answers(studies: list[dict], chosen: list[str], world: int) -> dict[str, np.ndarray]:
    """What an analyst using the chosen model would report in each study."""
    return {
        key: np.array([s[name][key][world] for s, name in zip(studies, chosen, strict=True)])
        for key in ("effect", "low", "high")
    }


def typical_error(effect: np.ndarray) -> np.ndarray:
    return np.sqrt((effect**2).mean(axis=-1))


def quality(answer: dict[str, np.ndarray]) -> dict:
    effect = answer["effect"]
    return {
        "bias": round(float(effect.mean())),
        "bias_simulation_error": round(float(effect.std(ddof=1) / np.sqrt(len(effect)))),
        "typical_error": round(float(typical_error(effect))),
        "coverage": round(float(((answer["low"] <= 0) & (0 <= answer["high"])).mean()), 4),
    }


def compare(own: np.ndarray, other: np.ndarray, draws: int = 5000, flips: int = 10000) -> dict:
    """Typical error of one strategy minus another's on the same studies, with a sign-flip test."""
    rng = np.random.default_rng(0)
    sample = rng.integers(0, len(own), (draws, len(own)))
    low, high = np.quantile(
        typical_error(own[sample]) - typical_error(other[sample]), [0.025, 0.975]
    )
    gaps = own**2 - other**2
    # If the two were equally good, each study's gap could as easily have had the other sign.
    flipped = np.abs(rng.choice([-1, 1], (flips, len(gaps))) @ gaps)
    extreme = np.count_nonzero(flipped >= abs(gaps.sum()) * (1 - 1e-12))
    return {
        "difference": round(float(typical_error(own) - typical_error(other))),
        "ci95": [round(float(low)), round(float(high))],
        "p": (1 + extreme) / (1 + flips),
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm's correction for testing several things at once."""
    order = np.argsort(p_values)
    corrected, largest = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, p_values[i] * (len(p_values) - rank)))
        corrected[i] = largest
    return corrected


def assess_rule(studies: list[dict]) -> dict:
    chosen = picks(studies)
    kept = [(s, name) for s, name in zip(studies, chosen, strict=True) if name is not None]
    used, names = [s for s, _ in kept], [name for _, name in kept]
    count = Counter(names)
    report: dict = {
        "studies": len(studies),
        "no_model_allowed": len(studies) - len(used),
        "picked": {name: count[name] for name in MODELS},
        "worlds": {},
    }
    for w, world in enumerate(PAIR_WORLDS):
        always = {name: answers(used, [name] * len(used), w) for name in DEFENSIBLE}
        rule = answers(used, names, w)
        report["worlds"][world] = {
            "rule": quality(rule),
            "always": {name: quality(answer) for name, answer in always.items()},
        }
        if world == MAIN_WORLD:
            results = {n: compare(rule["effect"], a["effect"]) for n, a in always.items()}
            fixed = holm([r["p"] for r in results.values()])
            for result, p in zip(results.values(), fixed, strict=True):
                result["p"], result["holm_p"] = round(result["p"], 4), round(p, 4)
            report["rule_minus_always"] = results
    return report


def main() -> None:
    report = {"rule": assess_rule(json.loads(STUDIES_PATH.read_text()))}
    Path("results/balance_rule.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
