# Plan: does the method find an effect where there cannot be one?

Written before any placebo estimate below was worked out.

## Why

Without an experiment, nobody can check directly whether a method has removed the differences between the groups. But there is an indirect check. Training cannot change what people earned *before* it. So run the same method on earlier earnings: the true effect is zero, and any other answer shows a difference the method failed to remove.

Heckman and Hotz proposed tests like this for job-training studies in [1989](https://doi.org/10.1080/01621459.1989.10478848).

## The test

- **Placebo outcome:** earnings in 1975. The quantity estimated is the same as before, the average effect on the trained, and its true value is $0.
- **Adjusted for:** age, education, race, marriage, degree and 1974 earnings. Earnings in 1975 are blanked out of every model, because they are now the outcome.
- **Methods:** the naive comparison, regression, and weighting with each of the [five propensity models](specifications.md), all without 1975 earnings. The balance rule picks among the five again, without seeing 1975 earnings.
- **Reference:** the real experiment, where groups were formed at random, so its placebo effect should be near zero.
- **Intervals** come from resampling people 500 times, with the same resamples for every method.

## How each result is read

"Not significantly different from zero" is not enough, because a very wide interval would always pass. So there are three verdicts:

| Verdict | Rule |
|---|---|
| **Fails** | The 95% interval excludes zero |
| **Passes** | The 90% interval lies wholly within ±$900 |
| **Cannot tell** | Anything else |

If both of the first two rules apply, the verdict is "fails". The $900 limit is half of the experiment's $1,794 estimate. A hidden difference of that size could change the decision about the programme. Requiring the 90% interval to fit inside a limit is the standard way to test that an effect is small, with a 5% error rate.

There is no correction for testing several methods. A correction would make it harder to fail, which is the wrong direction for a safety check.

## Already known

- Average 1975 earnings in each group are well known from earlier studies of this data: survey respondents earned roughly $12,000 more than trainees. So the naive result is not a blind prediction.
- In the experiment, trainees earned a few hundred dollars more than controls in 1975, a difference small enough to be chance.

## Expectations

1. The experiment does not fail.
2. The naive comparison, and weighting without earnings history, fail by thousands of dollars.
3. Regression and weighting with 1974 earnings give **negative** placebo effects. People often join training after a bad year, a pattern known as Ashenfelter's dip, from a [1978 paper](https://doi.org/10.2307/1924332). Survey respondents with equally low 1974 earnings are more likely to have recovered by 1975.
4. At least one of the four models that include 1974 earnings fails.

## Limits, stated in advance

- **The test is harder than the real analysis.** It adjusts for one year of past earnings, while the real one uses two. A method can fail here and still do well on 1978 earnings.
- **Passing proves little.** It says that one earlier difference was removed, not that none remains.
- Earnings in 1975 are treated as coming before training, as in earlier studies of this data.
- How often this test catches a bad method, and how often it raises a false alarm, will be measured by simulation in a second part.
