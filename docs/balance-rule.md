# Is "pick the best-balanced model" a good rule?

**Yes, as a safe default.** In 400 simulated studies with a true effect of $0, choosing the model that made the groups most alike gave 95% intervals that held the truth 94.5% of the time. It was not the most accurate choice, but it never picked the one model that is badly wrong.

The [plan](balance-rule-plan.md) was committed before the rule was applied to any study.

```bash
python -m causal_analyst.balance_rule    # seconds, from the saved studies
```

## What the rule picked

| Model | Picked, out of 400 |
|---|---|
| No earnings history | 0 |
| Simple | 0 |
| Published | 148 |
| Curved earnings | 121 |
| Every pair (the right model) | 131 |

At least one model rested on 30 or more effective controls in every study, so the rule always had a choice.

## How good its answers were

Main version, where earnings depend on pairs of covariates:

| Strategy | Bias | Typical error | Coverage | Rule's typical error minus this one's (95% CI) | Holm p |
|---|---|---|---|---|---|
| **The rule** | −$169 | $836 | 94.5% | | |
| Always simple | −$314 | $672 | 92.5% | +$164 ($103 to $226) | 0.0004 |
| Always published | −$199 | $798 | 94.3% | +$38 ($9 to $75) | 0.012 |
| Always curved earnings | −$217 | $811 | 94.8% | +$25 (−$5 to $63) | 0.15 |
| Always every pair | −$19 | $936 | 96.0% | −$101 (−$143 to −$61) | 0.0004 |

In the other two versions of earnings the rule's coverage was 94.5% and 94.8%, and its bias −$34 and −$60. Always using the simple model covered only 87.8% in one of them.

- **It avoids the disaster.** The model without earnings history, whose intervals never held the truth, was never picked.
- **It costs a little accuracy.** Always using the published model was $38 more accurate. But an analyst with real data cannot know in advance which fixed model will do well.
- **It does not find the right model.** It picked it in 131 of 400 studies, about as often as the two others it used. Good balance means the groups look alike, not that the model is true.

## What if the analyst picks the answer they like?

Training did nothing in these studies, so an interval wholly above zero is a false claim that it helped. An analyst who tries all four models that include past earnings can report any claim that any of them makes.

| Version of earnings | The rule | Any of the four models | Average of the largest estimate (truth is $0) |
|---|---|---|---|
| Pairs (main) | 2 of 400, 0.5% (0.1% to 1.8%) | 3 of 400, 0.8% (0.2% to 2.2%) | +$144 |
| Straight line | 10 of 400, 2.5% (1.2% to 4.6%) | 16 of 400, 4.0% (2.3% to 6.4%) | +$299 |
| Curved | 5 of 400, 1.3% (0.4% to 2.9%) | 7 of 400, 1.8% (0.7% to 3.6%) | +$201 |

- **Free choice helped false claims less than expected.** They rose by about half, not double. The four models see the same people, so they tend to be wrong together.
- **The main version cannot show much here.** Every model there leans below zero, which hides false claims of benefit, and 2 against 3 studies is too few to compare.
- **The estimate itself still shifts.** In the main version, reporting the largest of the four moves the average answer from −$169 under the rule to +$144.

## Against the expectations

1. **Never picks the model without earnings history:** held.
2. **Picks one of the two largest models in more than half of studies:** held, 252 of 400.
3. **Typical error between $798 and $936:** held, $836.
4. **Coverage of at least 92%:** held, 94.5%.
5. **Four models to choose from at least double the false claims:** wrong. 3 against 2 in the main version, 16 against 10 in the clearest one.

## What an analyst should take from this

- Fix the rule for choosing a model before looking at the outcome, and write it down.
- Balance is a good way to throw out a bad model. It is not evidence that the chosen one is right.
- Report the other defensible models too, as [this project does](specifications.md).

## Limits

- One simulated setting, built from one dataset.
- 400 studies pin coverage down to about ±2.5 points.
- Trying four similar models is mild. An analyst who also varies the covariates, the sample or the outcome has far more ways to find a false claim.
- The rule judges balance only on measured covariates, and every simulated study has all the important ones measured.
