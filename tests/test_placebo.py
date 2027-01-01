import numpy as np
import pytest

from causal_analyst.data import COVARIATES, Study
from causal_analyst.placebo import estimate, placebo_study, run, verdict

RE74, RE75 = COVARIATES.index("re74"), COVARIATES.index("re75")


def people(hidden_gap=0.0, size=3000, seed=0):
    """Low 1974 earners train more often. `hidden_gap` is a 1975 drop that 1974 cannot explain."""
    rng = np.random.default_rng(seed)
    x = np.abs(rng.normal(size=(size, len(COVARIATES))))
    treated = rng.random(size) < 1 / (1 + np.exp(1 + x[:, RE74]))
    noise = rng.normal(scale=300, size=size)
    x[:, RE75] = 5000 + 1000 * x[:, RE74] + noise - hidden_gap * treated
    return Study(x, treated, rng.normal(size=size))


def test_earnings_in_1975_are_the_outcome_and_no_model_can_see_them():
    study = people()
    placebo = placebo_study(study)
    assert (placebo.y == study.x[:, RE75]).all() and (placebo.x[:, RE75] == 0).all()
    assert study.x[:, RE75].any()  # the original is left alone
    other = study.x.copy()
    other[:, RE75] = 1
    for method in ("regression", "simple", "every pair"):
        blank = estimate(placebo, method, 2, 0)[0]
        constant = estimate(Study(other, study.treated, placebo.y), method, 2, 0)[0]
        assert blank == pytest.approx(constant, abs=0.01)


def test_verdicts():
    rng = np.random.default_rng(0)
    assert verdict(rng.normal(0, 100, 5000)) == "passes"
    assert verdict(rng.normal(0, 2000, 5000)) == "cannot tell"  # wide is not a pass
    assert verdict(rng.normal(-3000, 500, 5000)) == "fails"
    assert verdict(rng.normal(300, 50, 5000)) == "fails"  # small, but clearly not zero


def test_a_hidden_difference_is_caught_and_a_removable_one_is_not_blamed():
    fair = run(people(), people(), draws=60)["methods"]
    assert fair["naive"]["verdict"] == "fails"  # no adjustment for 1974
    assert fair["regression"]["verdict"] == fair["simple"]["verdict"] == "passes"
    hidden = run(people(), people(hidden_gap=1500), draws=60)["methods"]
    for method in ("regression", "simple", "published"):
        assert hidden[method]["verdict"] == "fails"
        assert hidden[method]["effect"] == pytest.approx(-1500, abs=100)
