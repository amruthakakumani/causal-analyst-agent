import numpy as np
import pytest

from causal_analyst import model_reliability
from causal_analyst.data import COVARIATES, Study
from causal_analyst.fast import WeightedModel
from causal_analyst.model_reliability import effects, extra_error, one_study, run, summarise
from causal_analyst.simulate import build_pair_population
from causal_analyst.specifications import MODELS, features


@pytest.fixture(scope="module")
def population():
    """Training and earnings both depend on age and education together."""
    rng = np.random.default_rng(3)
    x = np.abs(rng.normal(size=(1500, len(COVARIATES))))
    age, education = x[:, COVARIATES.index("age")], x[:, COVARIATES.index("educ")]
    pair = (age - age.mean()) * (education - education.mean())
    treated = rng.random(len(x)) < 1 / (1 + np.exp(1.5 - 2 * pair))
    y = 2000 * pair + rng.normal(scale=1000, size=len(x))
    return build_pair_population(Study(x, treated, y))


def test_simple_model_misses_the_truth_and_the_right_one_holds_it(population):
    pairs = summarise(run(population, studies=40, draws=60))["pairs"]
    assert abs(pairs["every pair"]["bias"]) < 0.3 * abs(pairs["simple"]["bias"])
    assert pairs["every pair"]["coverage"] > 0.8
    assert pairs["simple"]["coverage"] < 0.6


def test_effects_match_the_published_calculation_in_every_world(population):
    rng = np.random.default_rng(0)
    treated, y = rng.random(1500) < 0.3, rng.normal(size=(1500, 3))
    model = WeightedModel(features("simple", population.x), treated)
    assert effects(model.weights(), treated, y) == pytest.approx([model.effect(c) for c in y.T])


def test_summary_matches_a_hand_count_and_reports_failures():
    def found(effect, low, high):
        return {"effect": [effect] * 3, "low": [low] * 3, "high": [high] * 3}

    studies = [dict.fromkeys(MODELS, found(*v)) for v in [(1, -1, 3), (3, 1, 5), (5, 2, 8)]]
    studies.append({**dict.fromkeys(MODELS, found(3, -1, 7)), "every pair": None})
    report = summarise(studies)["straight"]
    assert report["simple"]["bias"] == 3 and report["simple"]["coverage"] == 0.5
    assert report["simple"]["could_not_be_fitted"] == 0
    assert report["every pair"]["could_not_be_fitted"] == 1
    assert report["every pair"]["coverage"] == round(1 / 3, 4)


def test_a_model_that_does_not_converge_is_recorded(population, monkeypatch):
    def fail(*_):
        raise RuntimeError("the propensity model did not converge")

    monkeypatch.setattr(model_reliability, "WeightedModel", fail)
    assert one_study(population, draws=2, seed=0) == dict.fromkeys(MODELS)


def test_extra_error_compares_models_on_the_same_studies():
    def found(effect):
        return {"effect": [effect] * 3}

    studies = [
        {**dict.fromkeys(MODELS, found(sign * 300)), "every pair": found(sign * 100)}
        for sign in (1, -1) * 20
    ]
    result = extra_error(studies)["pairs"]["simple"]
    assert result == {"difference": 200, "ci95": [200, 200]}
