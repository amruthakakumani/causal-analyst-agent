import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.fast import WeightedModel
from causal_analyst.simulate import build_pair_population, build_population, draw_study
from causal_analyst.specifications import features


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


@pytest.fixture(scope="module")
def pair_study():
    """People are trained when age and education are both high or both low."""
    rng = np.random.default_rng(3)
    x = np.abs(rng.normal(size=(6000, len(COVARIATES))))
    age, education = x[:, COVARIATES.index("age")], x[:, COVARIATES.index("educ")]
    pair = (age - age.mean()) * (education - education.mean())
    treated = rng.random(len(x)) < 1 / (1 + np.exp(1.5 - 2 * pair))
    return Study(x, treated, 2 * pair + rng.normal(size=len(x)))


def test_only_the_model_with_pairs_recovers_the_truth_when_pairs_decide(pair_study):
    population = build_pair_population(pair_study)
    rng = np.random.default_rng(4)
    errors = {"simple": [], "every pair": []}
    for _ in range(20):
        treated, y = draw_study(population, rng, effect=0)
        for name, found in errors.items():
            found.append(WeightedModel(features(name, population.x), treated).effect(y[:, 2]))
    right, wrong = (abs(np.mean(errors[name])) for name in ("every pair", "simple"))
    simulation_error = np.std(errors["simple"], ddof=1) / np.sqrt(20)
    assert wrong > 10 * simulation_error  # far more than chance
    assert wrong > 3 * right


def test_pair_population_has_three_worlds_and_as_many_trained_people(pair_study):
    population = build_pair_population(pair_study)
    assert population.expected.shape == (6000, 3) and len(population.errors) == 3
    assert population.chance.sum() == pytest.approx(pair_study.treated.sum(), rel=1e-6)
    assert all(abs(e.mean()) < 1e-9 for e in population.errors)
