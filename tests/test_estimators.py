import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.diagnostics import balance, effective_sample_size
from causal_analyst.estimators import (
    att_weights,
    bootstrap,
    difference_in_means,
    regression,
    weighting,
)

TRUE_EFFECT = 2.0


@pytest.fixture(scope="module")
def confounded():
    """Older people are both more likely to be trained and better paid."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, len(COVARIATES)))
    treated = rng.random(len(x)) < 1 / (1 + np.exp(1.5 - x[:, 0]))
    y = 3 * x[:, 0] + TRUE_EFFECT * treated + rng.normal(size=len(x))
    return Study(x, treated, y)


def test_naive_comparison_is_biased(confounded):
    assert difference_in_means(confounded) > TRUE_EFFECT + 1


@pytest.mark.parametrize("estimator", [regression, weighting])
def test_adjustment_recovers_the_known_effect(confounded, estimator):
    assert estimator(confounded) == pytest.approx(TRUE_EFFECT, abs=0.15)


def test_weighting_balances_the_confounder(confounded):
    assert abs(balance(confounded)["age"]) > 0.5
    assert abs(balance(confounded, att_weights(confounded))["age"]) < 0.05


def test_bootstrap_spread_matches_theory():
    rng = np.random.default_rng(1)
    study = Study(rng.normal(size=(800, 8)), np.arange(800) < 400, rng.normal(size=800))
    spread = bootstrap(study, difference_in_means, draws=1000).std()
    assert spread == pytest.approx(np.sqrt(2 / 400), rel=0.15)


def test_effective_sample_size():
    assert effective_sample_size(np.ones(10)) == pytest.approx(10)
    assert effective_sample_size(np.array([1.0, 0, 0])) == pytest.approx(1)
