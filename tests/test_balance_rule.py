import numpy as np
import pytest

from causal_analyst.balance_rule import (
    assess_rule,
    compare,
    false_claims,
    holm,
    picks,
    quality,
    share,
)
from causal_analyst.specifications import MODELS


def fitted(effect, imbalance, people=100.0):
    return {
        "effect": [effect] * 3,
        "low": [effect - 10] * 3,
        "high": [effect + 10] * 3,
        "worst_imbalance": imbalance,
        "effective_controls": people,
    }


def make_study(best, effect=5):
    """`best` is the balanced model, with its own effect; the others are 20 off."""
    return {n: fitted(effect, 0.1) if n == best else fitted(20, 0.5) for n in MODELS}


def test_rule_takes_the_best_balance_among_models_with_enough_people():
    crowded = make_study("simple")
    crowded["simple"]["effective_controls"] = 12
    crowded["published"]["worst_imbalance"] = 0.4
    assert picks([make_study("every pair"), crowded]) == ["every pair", "published"]


def test_failed_fits_are_skipped_and_hopeless_studies_counted():
    failed = {**make_study("simple"), "simple": None}
    failed["curved earnings"]["worst_imbalance"] = 0.2
    hopeless = {name: fitted(0, 0.1, people=5) for name in MODELS}
    assert picks([failed, hopeless]) == ["curved earnings", None]
    report = assess_rule([make_study("simple"), make_study("published", 7), hopeless])
    assert report["no_model_allowed"] == 1
    assert report["picked"]["simple"] == 1 and sum(report["picked"].values()) == 2


def test_the_rule_is_scored_on_the_model_it_picked():
    studies = [make_study("simple", 5), make_study("published", -5)] * 10
    main = assess_rule(studies)["worlds"]["pairs"]
    assert main["rule"]["bias"] == 0
    assert main["rule"]["typical_error"] == 5 and main["rule"]["coverage"] == 1
    assert main["always"]["every pair"] == {
        "bias": 20,
        "bias_simulation_error": 0,
        "typical_error": 20,
        "coverage": 0,
    }


def test_quality_matches_a_hand_count():
    effect = np.array([-3.0, 3.0, 6.0])
    result = quality({"effect": effect, "low": effect - 4, "high": effect + 4})
    assert result["bias"] == 2 and result["coverage"] == round(2 / 3, 4)
    assert result["typical_error"] == round(np.sqrt(18))


def test_comparison_finds_a_real_difference_and_ignores_none():
    rng = np.random.default_rng(1)
    small, large = rng.normal(scale=500, size=400), rng.normal(scale=900, size=400)
    found = compare(small, large)
    assert found["ci95"][1] < 0 and found["p"] < 0.001
    assert compare(small, small) == {"difference": 0, "ci95": [0, 0], "p": 1.0}


def test_sign_flip_test_rarely_fires_when_strategies_are_equal():
    rng = np.random.default_rng(2)
    p = [compare(*rng.normal(size=(2, 60)), draws=2, flips=400)["p"] for _ in range(400)]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.035)


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_free_choice_claims_whatever_any_model_claims():
    # The rule picks "simple" every time. Its interval clears zero in the first study only.
    honest = {name: fitted(0, 0.5) for name in MODELS}
    honest["simple"]["worst_imbalance"] = 0.1
    both = {**honest, "simple": fitted(15, 0.1)}
    tempting = {**honest, "every pair": fitted(40, 0.5)}
    # A model outside the defensible four must not count as a claim.
    careless = {**honest, "no earnings history": fitted(99, 0.9)}
    result = false_claims([both, tempting, careless, honest])["worlds"]["pairs"]
    assert result["rule"]["count"] == 1
    assert result["any_of_the_four"]["count"] == 2
    assert result["only_with_free_choice"] == 1
    assert result["bias_of_the_largest_estimate"] == round((15 + 40) / 4)


def test_exact_interval_matches_published_values():
    # Zero of 100 has the known upper limit 1 - 0.025 ** (1 / 100).
    assert share(np.zeros(100, bool))["ci95"] == [0, round(1 - 0.025 ** (1 / 100), 4)]
    assert share(np.arange(100) < 10)["ci95"] == [0.0490, 0.1762]
    assert share(np.ones(5, bool))["ci95"][1] == 1
