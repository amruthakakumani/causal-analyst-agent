import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.estimators import (
    difference_in_means,
    propensity_features,
    regression,
    weighting,
)
from causal_analyst.fast import FastStudy, WeightedModel, fit_logistic

SLOW = [difference_in_means, regression, weighting]


@pytest.fixture(scope="module")
def study():
    """Dollar-sized earnings, many zeros and few trained people, like the real data."""
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(3000, len(COVARIATES))))
    x[:, -2:] = np.where(rng.random((3000, 2)) < 0.2, 0, rng.gamma(2, 7000, (3000, 2)))
    treated = rng.random(3000) < 1 / (1 + np.exp(1 + x[:, -1] / 5000))
    return Study(x, treated, 0.5 * x[:, -1] + rng.gamma(2, 3000, 3000))


@pytest.fixture(scope="module")
def fast(study):
    outcomes = np.column_stack([study.y, 2 * study.y])
    return FastStudy(study.x, propensity_features(study), study.treated, outcomes)


def test_full_sample_estimates_match(study, fast):
    result = fast.estimates(np.ones(len(study.y)))
    assert result[:, 0] == pytest.approx([f(study) for f in SLOW], abs=2)
    assert np.allclose(result[:, 1], 2 * result[:, 0])


def test_resampled_estimates_match(study, fast):
    rng = np.random.default_rng(1)
    for _ in range(5):
        rows = rng.choice(len(study.y), len(study.y))
        copy = Study(study.x[rows], study.treated[rows], study.y[rows])
        result = fast.estimates(np.bincount(rows, minlength=len(study.y)))
        assert result[:, 0] == pytest.approx([f(copy) for f in SLOW], abs=5)


def test_bootstrap_keeps_both_group_sizes(study, fast, monkeypatch):
    seen = []
    monkeypatch.setattr(fast, "estimates", lambda counts: seen.append(counts) or np.zeros((3, 2)))
    fast.bootstrap(4, np.random.default_rng(2))
    assert {int(c[study.treated].sum()) for c in seen} == {int(study.treated.sum())}
    assert {int(c.sum()) for c in seen} == {len(study.y)}


def test_weighted_model_matches_the_published_method(study, fast):
    model = WeightedModel(propensity_features(study), study.treated)
    assert model.effect(study.y) == pytest.approx(weighting(study), abs=2)
    counts = np.random.default_rng(3).integers(0, 3, len(study.y))
    assert model.effect(study.y, counts) == pytest.approx(fast.estimates(counts)[2, 0])


def test_same_seed_gives_paired_resamples(study):
    model = WeightedModel(propensity_features(study), study.treated)
    first, second = model.bootstrap(study.y, 5, seed=1), model.bootstrap(study.y + 100, 5, seed=1)
    assert np.allclose(first, second)  # adding the same amount for everyone changes nothing
    assert not np.allclose(first, model.bootstrap(study.y, 5, seed=2))


def test_fit_survives_groups_that_barely_overlap():
    """One feature almost separates the groups, which makes a plain Newton step overshoot."""
    x = np.linspace(-3, 3, 400)
    target = x > 0
    target[[195, 205]] = [True, False]
    design = np.column_stack([x * 10, np.ones(400)])
    beta = fit_logistic(design, target, np.ones(400), np.zeros(2))
    p = 1 / (1 + np.exp(-(design @ beta)))
    assert np.abs(design.T @ (p - target)).max() < 0.01
