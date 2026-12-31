# Plan: is "pick the best-balanced model" a good rule?

Written before the rule was applied to any simulated study.

## Why

The [five propensity models](specifications.md) gave estimates from −$2,804 to +$1,842. The rule for choosing between them was: take the model whose weighted groups are most alike, among those resting on at least 30 effective controls. It never looks at the outcome. An agent could follow it, so it should be tested first.

## Data

The [400 simulated studies](specifications.md) already saved in `results/model_reliability_studies.json`. The true effect is $0. For each model, every study holds its estimate, its 95% interval, its worst imbalance and its effective controls. Nothing is simulated again.

**Already known:** how each model does when it is always used. **Not known:** which model the rule picks in any study.

## Question 1: does the rule choose well?

Apply the rule to each study, with all five models on offer, then treat its choice as the analyst's answer.

- **Reported:** how often each model is picked, bias, typical error (root mean squared error) and coverage of the picked model's interval. Studies where no model has 30 effective controls are counted and left out.
- **Main comparison:** typical error of the rule against always using each of the four models that include past earnings, on the same studies, in the main version (pairs). Differences come with 95% intervals from resampling studies 5,000 times. Four paired sign-flip tests (10,000 flips) on squared error, Holm-corrected.
- **Coverage is good enough** if it is at least 92%, the limit used before.
- The other two versions of earnings are reported as secondary, without tests.

**Expectations**

1. The rule never picks the model without earnings history.
2. It picks one of the two largest models, curved earnings or every pair, in more than half of studies, because extra terms make groups more alike.
3. Its typical error lies between the published model's $798 and the every pair model's $936.
4. Its coverage is at least 92%, though the interval ignores that a choice was made.

## Question 2: what if the analyst picks the answer they like?

The contrast that shows what the rule protects against. Among the four models that include past earnings, how often is there at least one whose interval lies wholly above zero? With a true effect of $0, each of those is a false claim that training helped. One honest model should do this in about 2.5% of studies.

Reported with an exact 95% interval, next to the same rate for each single model and for the rule, plus the bias from always reporting the largest of the four estimates.

**Expectation:** having four models to choose from at least doubles the false claims of the rule.

## Limits known in advance

- One simulated setting, built from one dataset. The rule could do worse elsewhere.
- 400 studies pin coverage down to about ±2.5 points.
- The rule judges balance only on measured covariates.
