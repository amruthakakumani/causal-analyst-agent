import numpy as np
import pytest

from causal_analyst.compare_models import judge_balance, run
from causal_analyst.data import COVARIATES, Study


@pytest.fixture(scope="module")
def study():
    """People with low past earnings are trained more often and earn less later. No effect."""
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(3000, len(COVARIATES))))
    past = x[:, COVARIATES.index("re75")]
    treated = rng.random(3000) < 1 / (1 + np.exp(1 + past))
    return Study(x, treated, 1000 * past + rng.normal(scale=300, size=3000))


def test_leaving_out_past_earnings_is_caught_by_balance_and_biases_the_effect(study):
    report = run(study, benchmark=0, draws=40)
    bad, good = report["models"]["no earnings history"], report["models"]["simple"]
    assert bad["worst_imbalance"] > 0.2 > good["worst_imbalance"]
    assert bad["ci95"][1] < 0  # misses the true effect of 0
    assert good["ci95"][0] <= 0 <= good["ci95"][1]
    assert report["chosen_by_balance"] != "no earnings history"


def test_reference_differs_from_itself_by_nothing(study):
    reference = run(study, benchmark=0, draws=10)["models"]["published"]
    assert reference["minus_published"] == 0
    assert reference["minus_published_ci95"] == [0, 0]


def test_the_choice_cannot_see_later_earnings(study):
    shuffled = Study(study.x, study.treated, np.random.default_rng(1).permutation(study.y))
    for model in ("simple", "every pair"):
        assert judge_balance(study, model) == judge_balance(shuffled, model)
