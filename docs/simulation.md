# Can the published intervals be trusted?

**Weighting: yes, in this favourable test, but it often misses a real effect.** Its 95% interval held the truth in about 94% of simulated studies. It would also have failed to detect an effect the size of the experiment's about 4 times in 10.

**Regression: only if its straight-line assumption is right.** Otherwise its interval held the truth 79% of the time.

The [plan](simulation-plan.md) was committed before any simulation was run.

```bash
python -m causal_analyst.reliability   # about 6 minutes on 4 cores, saves results/reliability.json
```

## Results

400 simulated studies per world, each with the real people, about 185 of them trained, and a true effect of $0:

| World | Method | Bias | Typical error | Coverage of 95% interval | Power at $1,794 |
|---|---|---|---|---|---|
| Straight | Naive | −$9,190 | $9,208 | 0% | see note |
| | Regression | −$1 | $573 | 92.8% | 90% |
| | Weighting | +$9 | $846 | 94.0% | 62% |
| Curved | Naive | −$9,769 | $9,783 | 0% | see note |
| | Regression | **−$594** | $816 | **79.3%** | 59% |
| | Weighting | −$16 | $845 | 94.5% | 60% |

With 400 studies, coverage is known to about ±2.5 points, or ±4 for the 79.3%. Bias is known to within about $85.

**Note:** the naive interval always excludes $0, but on the wrong side. It would report harm with confidence every time, so its "power" means nothing.

## Against the expectations

1. **Naive almost never contains the truth:** held. It never did.
2. **Regression near 95% in the straight world, lower in the curved one:** held. The 92.8% is a little low, but above the 92% limit set in the plan. In the curved world regression is unreliable by that limit.
3. **Weighting below 95% in both worlds:** not supported. 94.0% and 94.5% cannot be told apart from 95%. Few effective people made the interval wide, not wrong.

## What this means for the real result

- Weighting's published interval, $21 to $3,160, is believable **if** its assumptions hold: the propensity model is right and nothing important is unmeasured.
- Its lower end sits just above $0, and 60% power means a similar study would often have missed the effect.
- Regression is more precise when its assumption holds, and biased when it does not. On real data nobody says which world you are in.

## A check on the check

A faster resampling routine was written for this. The first version disagreed with the published weighting estimate, $1,248 against $1,590, because it applied the penalty far too strongly. That was fixed before any simulation was run. The two now agree exactly for the naive and regression estimates. For weighting they differ by $3 on the full data and by at most $54 over 60 resamples, because scikit-learn stops slightly earlier.

## Limits

- The propensity model is correct by design here. The next step tests what happens when it is not.
- The effect is the same for everyone, and errors are unrelated to who the person is.
- Every covariate that matters is measured. No simulation can show that for the real study.
- One dataset, and 200 resamples instead of the published 500.
