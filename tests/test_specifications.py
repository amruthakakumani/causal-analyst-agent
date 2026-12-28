import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.estimators import propensity_features
from causal_analyst.specifications import MODELS, features


@pytest.fixture(scope="module")
def x():
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(200, len(COVARIATES)))) + 1
    x[:50, COVARIATES.index("re74")] = 0
    x[:80, COVARIATES.index("re75")] = 0
    x[:, COVARIATES.index("black")] = np.arange(200) % 2 == 0
    x[:, COVARIATES.index("hisp")] = np.arange(200) % 4 == 1
    return x


def test_column_counts_match_the_plan(x):
    counts = {name: features(name, x).shape[1] for name in MODELS}
    assert counts == {
        "no earnings history": 6,
        "simple": 8,
        "published": 12,
        "curved earnings": 14,
        "every pair": 14 + 28,
    }


def test_published_model_is_the_one_already_published(x):
    study = Study(x, np.arange(200) < 50, np.zeros(200))
    assert np.allclose(features("published", x), propensity_features(study))


def test_past_earnings_cannot_reach_the_model_without_them(x):
    changed = x.copy()
    changed[:, [COVARIATES.index("re74"), COVARIATES.index("re75")]] = 7
    name = "no earnings history"
    assert np.array_equal(features(name, x), features(name, changed))
    assert not np.array_equal(features("simple", x), features("simple", changed))


def test_a_product_that_is_always_zero_has_no_influence(x):
    """Nobody is recorded as both black and Hispanic here."""
    columns = features("every pair", x)
    assert np.isfinite(columns).all()
    assert (np.abs(columns).max(axis=0) == 0).sum() == 1
