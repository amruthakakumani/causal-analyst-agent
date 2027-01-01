# Causal Inference Agent: Did the Programme Really Work?

Can an AI analyst tell a real effect from a misleading one? This project builds the statistical tools first and checks them against a real experiment. The agent that chooses between them comes next.

**Who it is for:** analysts deciding whether to keep or expand a programme when no randomised experiment is available.

## The test case

In the 1970s, a US job-training programme picked trainees at random, which gives a trustworthy estimate of its effect: about **+$1,794** in yearly earnings. Now throw the random control group away and compare the same trainees with ordinary survey respondents, as analysts often have to. Which methods still find the answer?

| Method | Estimated effect | 95% CI |
|---|---|---|
| **Experiment (benchmark)** | **+$1,794** | $571 to $2,964 |
| Naive comparison | −$8,498 | −$9,581 to −$7,407 |
| Regression adjustment | +$690 | −$460 to $1,898 |
| Propensity weighting | +$1,590 | $21 to $3,160 |

The naive comparison gets the sign wrong: it makes helpful training look harmful, because survey respondents already earned far more. Weighting lands closest to the experiment, though its interval is wide and also contains the regression estimate.

**The catch:** only a few survey respondents resemble the trainees. After weighting, 15,992 of them carry the information of about 104. Full numbers: [`results/lalonde.json`](results/lalonde.json).

**Can those intervals be trusted?** In 400 simulated studies with a known effect, weighting's 95% interval held the truth 94% of the time, but would have missed an effect of this size about 4 times in 10. Regression's held it only 79% of the time when its straight-line assumption was wrong. [Full simulation](docs/simulation.md).

**Does the choice of model matter?** Yes. Four defensible propensity models put the effect anywhere from +$1,180 to +$1,842, and leaving out past earnings flips it to −$2,804. In 400 simulated studies, the published model's intervals held the truth 94% of the time even when it was too simple. [All five models](docs/specifications.md).

**How should an analyst choose one?** By how alike it makes the groups, before looking at earnings. In the same simulated studies that rule never picked the misleading model, and its intervals held the truth 94.5% of the time. [Testing the rule](docs/balance-rule.md).

**A warning sign:** training cannot change earnings from before it, yet every method finds an "effect" on 1975 earnings, about −$1,400 even with the best adjustments. The experiment does not. Adjusting for one year of past earnings leaves a real difference between the groups. [The placebo test](docs/placebo.md).

## Run it

```bash
pip install -e ".[dev]"
causal-analyst    # downloads the data, reproduces the table
pytest
```

## How it works

- **`estimators.py`**: the three methods, with intervals from resampling people 500 times.
- **`diagnostics.py`**: checks how similar the groups are, and how many people the weighted group is really worth.
- **Tests** use simulated data with a known effect, so a biased method fails.

## Limits

- **One dataset.** Doing well here does not show that weighting wins in general.
- **Unmeasured differences stay hidden.** Every method here assumes the recorded covariates capture what matters. The placebo test gives a reason to doubt it, and only the experiment can check it fully.
- **The AI agent is not built yet.**

## Next

- [x] Check the intervals on [simulated studies with a known effect](docs/simulation.md)
- [x] Compare [several propensity specifications](docs/specifications.md), and test [the rule for choosing one](docs/balance-rule.md)
- [ ] Placebo test on 1975 earnings, before the training ([every method fails it](docs/placebo.md); measuring how well the test works is next)
- [ ] Doubly robust estimator that combines regression and weighting
- [ ] Matching, and trimming people with no comparable counterpart
- [ ] Sensitivity analysis: how strong would a hidden confounder have to be?
- [ ] Written guide for choosing a method, to become the agent's reference material (RAG)
- [ ] Agent that runs the diagnostics, picks a method and explains its choice
- [ ] Score the agent on simulated studies where the right answer is known

Data: LaLonde (1986) and Dehejia and Wahba (1999), downloaded from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/).
