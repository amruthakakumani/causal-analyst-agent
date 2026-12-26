import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.simulate import build_population, draw_study


@pytest.fixture(scope="module")
def population():
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(5000, len(COVARIATES))))
    treated = rng.random(len(x)) < 1 / (1 + np.exp(2 - x[:, 0]))
    y = 3 * x[:, 0] + rng.normal(size=len(x))
    return build_population(Study(x, treated, y))


def test_training_follows_each_persons_chance(population):
    rng = np.random.default_rng(1)
    share = np.mean([draw_study(population, rng)[0] for _ in range(300)], axis=0)
    likely = population.chance > np.median(population.chance)
    assert share[likely].mean() == pytest.approx(population.chance[likely].mean(), abs=0.01)
    assert share[~likely].mean() == pytest.approx(population.chance[~likely].mean(), abs=0.01)


def test_the_effect_is_exactly_what_was_asked_for(population):
    treated, without = draw_study(population, np.random.default_rng(2), effect=0)
    same_treated, with_effect = draw_study(population, np.random.default_rng(2), effect=5)
    assert (treated == same_treated).all()
    assert np.allclose((with_effect - without)[treated], 5)
    assert np.allclose((with_effect - without)[~treated], 0)


def test_errors_average_zero_so_they_add_no_bias(population):
    assert all(abs(e.mean()) < 1e-9 for e in population.errors)
