import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.reliability import run, summarise


def test_summary_matches_a_hand_count():
    # Four studies: two intervals hold 0, and two are entirely above it.
    estimate, low, high = [0, 2, 4, 6], [-1, -1, 1, 5], [1, 3, 5, 7]
    results = np.array([estimate, low, high], dtype=float).T[:, :, None, None]
    result = summarise(np.broadcast_to(results, (4, 3, 3, 2)), effect=1.5)["curved"]["weighting"]
    assert result["bias"] == 3
    assert result["coverage"] == 0.5
    assert result["power"] == 1.0
    assert summarise(np.broadcast_to(results, (4, 3, 3, 2)), effect=0.5)["straight"]["naive"][
        "power"
    ] == 0.5


def test_good_overlap_gives_reliable_intervals_and_a_misleading_naive_one():
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(600, len(COVARIATES))))
    treated = rng.random(600) < 1 / (1 + np.exp(1 - x[:, 0]))
    study = Study(x, treated, 5000 * x[:, 0] + rng.normal(scale=1000, size=600))
    straight = run(study, studies=100, draws=100)["worlds"]["straight"]
    assert straight["regression"]["coverage"] > 0.85
    assert straight["weighting"]["coverage"] > 0.85
    assert straight["naive"]["coverage"] < 0.3
    assert straight["regression"]["bias"] == pytest.approx(0, abs=60)
