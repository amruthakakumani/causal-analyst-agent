from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load
from .diagnostics import balance, effective_sample_size
from .estimators import att_weights, bootstrap, difference_in_means, regression, weighting


def main() -> None:
    parser = argparse.ArgumentParser(prog="causal-analyst")
    parser.add_argument("--out", type=Path, default=Path("results/lalonde.json"))
    parser.add_argument("--draws", type=int, default=500)
    args = parser.parse_args()

    experiment, observational = load()
    runs = {
        "experiment": (experiment, difference_in_means),
        "naive": (observational, difference_in_means),
        "regression": (observational, regression),
        "weighting": (observational, weighting),
    }
    report: dict = {"estimates": {}}
    for name, (study, estimator) in runs.items():
        low, high = np.quantile(bootstrap(study, estimator, args.draws), [0.025, 0.975])
        report["estimates"][name] = {
            "effect": round(estimator(study)),
            "ci95": [round(low), round(high)],
        }
    weights = att_weights(observational)
    report["balance_before"] = balance(observational)
    report["balance_after_weighting"] = balance(observational, weights)
    report["controls"] = int((~observational.treated).sum())
    report["controls_effective"] = round(effective_sample_size(weights[~observational.treated]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
