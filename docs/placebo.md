# Does the method find an effect where there cannot be one?

**Yes, every method does.** Training cannot change what people earned before it. Yet every method applied to the survey comparison finds that training "lowered" 1975 earnings, by about $1,400 even after the best adjustments.

The [plan](placebo-plan.md) was committed before any of these estimates was worked out. This is the first of two parts. The second will measure how well the test itself works.

```bash
python -m causal_analyst.placebo    # about 25 seconds
```

## Results

The outcome is earnings in 1975, and the true effect is $0. Every model adjusts for age, education, race, marriage, degree and, except where noted, 1974 earnings.

| Method | Placebo effect | 95% CI | Verdict |
|---|---|---|---|
| **Experiment (random groups)** | **+$265** | −$300 to $866 | **Passes** |
| Naive comparison | −$12,119 | −$12,576 to −$11,685 | Fails |
| Regression | −$1,370 | −$1,921 to −$894 | Fails |
| Weighting: no earnings history | −$5,201 | −$5,892 to −$4,519 | Fails |
| Weighting: simple | −$1,397 | −$1,950 to −$922 | Fails |
| Weighting: published (chosen by balance) | −$1,469 | −$2,579 to −$589 | Fails |
| Weighting: curved earnings | −$1,455 | −$2,573 to −$580 | Fails |
| Weighting: every pair | −$1,537 | −$3,219 to −$350 | Fails |

"Fails" means the 95% interval excludes zero. "Passes" needs the whole 90% interval within ±$900, so a vague answer cannot pass.

## Against the expectations

1. **The experiment does not fail:** held, and it passes the stricter test too.
2. **The naive comparison and the model without earnings history fail by thousands:** held.
3. **Regression and weighting give negative effects:** held for all of them.
4. **At least one of the four models with 1974 earnings fails:** held. All four do.

## What it means

- **Good balance was not enough.** The published model made the groups alike on everything it could see, with a worst imbalance of 0.11. The groups still differed by $1,469 on the thing it could not see.
- **Five adjustments agreeing does not make them right.** Regression and the four models with 1974 earnings all land between −$1,370 and −$1,537. They share the same blind spot, so their agreement says nothing about it.
- **It fits a known pattern.** People tend to join training after a bad year, known as [Ashenfelter's dip](https://doi.org/10.2307/1924332). Two people with equally low earnings in 1974 are not alike if one is about to have another bad year and then sign up. This data cannot prove that explanation.
- **One year of earnings is not enough to compare these groups.** The main analysis uses two, which removes this 1975 gap directly. Whether a similar gap remains in 1978 cannot be seen without the experiment.

## What an analyst should take from this

- Run a placebo test before trusting an adjusted comparison, and report it even when it fails.
- A failed placebo is a reason to look for more history or a better comparison group, not to try models until one passes.

## Limits

- **The test is harder than the real analysis,** which also adjusts for 1975 earnings. Failing here does not prove that the +$1,593 estimate for 1978 is wrong. It means the data gives less reason to trust it.
- A pass would prove little either: one earlier difference removed, not all of them.
- Earnings in 1975 are treated as coming before training, as in earlier studies of this data.
- One dataset. How often this test catches a bad method, and how often it raises a false alarm, is not measured yet.
