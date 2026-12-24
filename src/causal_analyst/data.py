"""The LaLonde job-training data, as prepared by Dehejia and Wahba."""

from __future__ import annotations

import csv
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/causaldata/"
COVARIATES = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]


@dataclass(frozen=True)
class Study:
    x: np.ndarray  # one column per covariate
    treated: np.ndarray  # bool
    y: np.ndarray  # 1978 earnings in dollars


def _read(name: str, folder: Path) -> list[dict[str, str]]:
    path = folder / f"{name}.csv"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE_URL}{name}.csv", timeout=60) as response:
            path.write_bytes(response.read())
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _study(rows: list[dict[str, str]]) -> Study:
    return Study(
        x=np.array([[float(r[c]) for c in COVARIATES] for r in rows]),
        treated=np.array([float(r["treat"]) == 1 for r in rows]),
        y=np.array([float(r["re78"]) for r in rows]),
    )


def load(folder: Path = Path("data")) -> tuple[Study, Study]:
    """Return (experiment, observational).

    Both share the same trainees. The experiment compares them with people
    randomly denied training. The observational study swaps those for
    ordinary survey respondents, which is the situation analysts usually face.
    """
    experiment = _read("nsw_mixtape", folder)
    survey = _read("cps_mixtape", folder)
    trainees = [r for r in experiment if float(r["treat"]) == 1]
    return _study(experiment), _study(trainees + survey)
