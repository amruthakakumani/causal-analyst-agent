# Plan: how much does the answer depend on the propensity model?

**Status:** written before fitting any model listed here except the published one. Results will go in a separate file. Anything decided later will be labelled exploratory.

## Why it matters

Weighting needs a model of who gets trained, and the analyst has to choose what goes in it. The published result, +$1,590, uses one choice. If other reasonable choices give very different answers, reporting only that one would hide the uncertainty a decision-maker needs to see.

There is also a trap. The experiment's answer, +$1,794, is already known here. Trying models until one lands near it would look like success and prove nothing. So the models and the rule for choosing between them are fixed now, and every result will be reported.

## The models

All use logistic regression with the same very small penalty as the published model.

| Name | What it includes |
|---|---|
| **No earnings history** | age, education, race, marriage and degree only |
| **Simple** | all 8 covariates, as they are |
| **Published** | simple, plus squared age and education, and flags for zero earnings in 1974 and 1975 |
| **Curved earnings** | published, plus squared 1974 and 1975 earnings |
| **Every pair** | curved earnings, plus the product of every pair of the 8 covariates |

The first is a deliberate bad choice. It leaves out past earnings, which an analyst without that data would have to do.

## Choosing without looking at the outcome

The preferred model is the one with the best balance, meaning the trained and the weighted untrained look most alike. 1978 earnings are not used.

- **Checklist:** the 8 covariates, the squares of age, education and both earnings, and the two zero-earnings flags. It is the same list for every model, whatever the model includes.
- **Score:** the largest standardised difference on that list. Smallest wins, and below 0.1 counts as acceptable.
- **Guard:** a model whose weights leave fewer than 30 effective comparison people cannot be chosen, because its answer would rest on too few people.

## What will be reported for every model

- The estimated effect on the trained, with a 95% interval from 500 resamples.
- Its difference from the published model, with an interval from the same resamples, so the comparison is paired.
- The balance score and the number of effective comparison people.
- The distance from the experiment, reported last and used for nothing. The experiment has its own wide interval, $571 to $2,964, so being closest to $1,794 does not make a model right.

There are no significance tests. The question is how far the answer moves, not whether it moves at all.

## Then a simulation

Real data cannot show which model is right. As in the [first simulation](simulation-plan.md), studies will be generated with a known effect, but this time training will follow the **every pair** model. Each simpler model is then wrong by design, and its bias and coverage can be measured. The same 92% limit marks an unreliable interval.

*Details added on 29 December, before running it.* The paragraph above did not say how earnings are made, and that matters: a wrong training model only causes bias if the thing it leaves out also affects earnings. So each study gets three versions of earnings:

| World | How untrained earnings are predicted |
|---|---|
| Straight | a straight line, as in the first simulation |
| Curved | adds squares and zero-earnings flags, as in the first simulation |
| **Pairs** | uses every term in the every pair model |

The **pairs** world is the main one, because there the simpler models leave out something that affects both training and earnings. All five models are fitted to every study. There are 400 studies with 200 resamples each and a true effect of $0, as before. Bias, coverage, typical error and interval width are reported for every model and world.

## Expectations

1. **No earnings history** gives a clearly worse answer: its interval does not contain $1,794.
2. The other four estimates span more than $500, even though each is a defensible choice.
3. **Every pair** has the best balance and the fewest effective people.
4. In the simulation, coverage falls below 92% for at least one of the simpler models.

## Assumptions and limits

- Every model assumes that nothing important is unmeasured. Good balance on measured things cannot check that.
- The published model's estimate was known before this plan was written. The others were not.
- Five models are a small sample of what an analyst might try.
- One dataset.
