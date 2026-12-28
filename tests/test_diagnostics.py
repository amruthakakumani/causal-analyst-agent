import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.diagnostics import checklist, choose_model, worst_imbalance


def test_worst_imbalance_finds_the_covariate_that_differs():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 1, size=(4000, len(COVARIATES)))
    treated = np.arange(4000) < 2000
    x[treated, COVARIATES.index("marr")] += 1.0  # one standard deviation
    study = Study(x, treated, np.zeros(4000))
    name, size = worst_imbalance(study, np.ones(4000))
    assert name == "marr"
    assert size == pytest.approx(1.0, abs=0.1)


def test_checklist_notices_a_spread_that_averages_hide():
    """Same mean earnings in both groups, but only one group varies."""
    x = np.full((400, len(COVARIATES)), 5.0)
    x += np.random.default_rng(1).normal(scale=0.1, size=x.shape)
    treated = np.arange(400) < 200
    x[treated, COVARIATES.index("re74")] = np.tile([1.0, 9.0], 100)
    x[~treated, COVARIATES.index("re74")] = 5.0
    name, size = worst_imbalance(Study(x, treated, np.zeros(400)), np.ones(400))
    assert name == "re74 squared" and size > 0.3
    assert len(checklist(x)) == 14


def test_choice_takes_the_best_balance_but_not_from_too_few_people():
    scores = {
        "a": {"worst_imbalance": 0.20, "effective_controls": 200},
        "b": {"worst_imbalance": 0.05, "effective_controls": 60},
        "c": {"worst_imbalance": 0.01, "effective_controls": 12},
    }
    assert choose_model(scores) == "b"
    with pytest.raises(ValueError, match="too few"):
        choose_model({"c": scores["c"]})


def test_an_item_that_never_varies_is_not_a_problem():
    x = np.random.default_rng(2).normal(5, 1, size=(100, len(COVARIATES)))  # no zero earnings
    _, size = worst_imbalance(Study(x, np.arange(100) < 50, np.zeros(100)), np.ones(100))
    assert np.isfinite(size)
