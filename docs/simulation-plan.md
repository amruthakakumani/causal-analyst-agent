# Plan: can the published intervals be trusted?

**Status:** written before running any simulation. Results will go in a separate file. Anything decided later will be labelled exploratory.

## Why it matters

The README reports weighting at +$1,590 with a 95% interval of $21 to $3,160. That interval came from resampling, which can fail when only about 104 of 15,992 comparison people carry the information. If a "95%" interval really holds the true effect 80% of the time, an analyst would be too sure of a wrong decision.

On real data the truth is unknown, so this cannot be checked. In a simulation it can.

## Simulated studies

Each simulated study keeps the 16,177 real people and their real covariates from the observational data, and changes two things:

- **Who is trained:** drawn at random using each person's fitted chance of being trained. About 185 people are trained each time, with the same poor overlap as the real data.
- **Earnings in 1978:** a predicted value plus a randomly drawn real prediction error. The effect of training is set to exactly $0 for everyone.

| World | How earnings are predicted | What it tests |
|---|---|---|
| Straight | a straight-line function of the covariates | regression's assumption is right |
| Curved | adds squares of age, education and past earnings, and flags for zero past earnings | regression's assumption is wrong |

The weighting model is correct in both worlds, so this is a favourable test for weighting.

## Measures

The quantity estimated is the average effect on the trained. For the naive comparison, regression and weighting:

- **Bias:** average estimate minus the true effect.
- **Coverage:** how often the 95% interval contains the true effect. With a true effect of $0, the false-alarm rate is 100% minus coverage.
- **Power:** how often the interval would exclude $0 if the true effect were $1,794, the experiment's estimate. Adding a constant effect shifts every estimate and interval by that amount, so no second simulation is needed.
- **Typical error:** root mean squared error.

400 simulated studies per world, with 200 resamples each. The simulation error on a coverage of 95% is about ±2 points.

## Expectations

1. The naive interval almost never contains the truth.
2. Regression coverage is near 95% in the straight world and lower in the curved one.
3. Weighting coverage is below 95% in both worlds, because so few people carry the weight.

An interval will be called unreliable if its coverage is below 92%.

## Limits

- The effect is the same for everyone and prediction errors are drawn without regard to who the person is. Real earnings are messier.
- Every covariate that matters is measured here. Real studies have no such guarantee.
- 200 resamples are used instead of the published 500, to keep the run short.
