# How much does the answer depend on the propensity model?

**Quite a lot.** Four defensible models put the effect of training anywhere from +$1,180 to +$1,842 a year. Leaving out past earnings flips the answer to −$2,804.

The [plan](specifications-plan.md), with the five models and the rule for choosing one, was committed before any new model was fitted.

```bash
python -m causal_analyst.compare_models   # under a minute, saves results/models.json
```

## All five models

| Model | Worst imbalance | Effective comparison people | Effect (95% CI) | Minus published (95% CI) |
|---|---|---|---|---|
| No earnings history | 1.62 (1975 earnings) | 616 | −$2,804 (−3,939 to −1,537) | −$4,397 (−5,529 to −3,295) |
| Simple | 0.56 (zero earnings in 1974) | 417 | +$1,180 (11 to 2,476) | −$413 (−1,258 to 404) |
| **Published (chosen)** | **0.110** (age) | 104 | **+$1,593 (38 to 3,166)** | |
| Curved earnings | 0.114 (age) | 103 | +$1,570 (−17 to 3,153) | −$23 (−192 to 211) |
| Every pair | 0.198 (age) | 67 | +$1,842 (128 to 3,653) | +$249 (−424 to 1,012) |

The worst imbalance is the largest standardised difference between the groups on a fixed checklist of 14 items. Smaller is better.

## The chosen model

The rule picked the published model, which has the smallest worst imbalance. Two cautions:

- **It just misses the plan's own bar.** 0.110 is above the 0.1 that the plan called acceptable, so no model here balances the groups fully. The later steps on matching and trimming deal with that.
- **The choice was close.** Curved earnings scored 0.114, and its estimate differs by only $23.

## The trap the plan was written to avoid

Every pair landed $48 from the experiment's +$1,794, closer than any other model. The chosen model is $201 away. Picking by closeness would have favoured a model with worse balance that rests on only 67 effective people. The experiment's own interval runs from $571 to $2,964, so a gap of $48 or $201 says nothing about which model is right. Without an experiment, nobody could have seen those distances at all.

## Against the expectations

1. **No earnings history gives a clearly worse answer:** held. Its interval is entirely below zero. The balance check exposed the problem without needing the experiment, because the checklist includes earnings even when the model does not.
2. **The other four span more than $500:** held. They span $662.
3. **Every pair has the best balance and the fewest effective people:** half wrong. It has the fewest people, but only the third-best balance. Adding terms does not guarantee better balance for these weights.
4. **Coverage in the simulation falls below 92% for at least one simpler model:** held. See below.

## Then a simulation, where the right model is known

```bash
python -m causal_analyst.model_reliability           # about 35 minutes on 4 cores
python -m causal_analyst.model_reliability --saved   # seconds, from the saved studies
```

In 400 simulated studies, who gets trained follows the every pair model, so the other four are wrong by design. The true effect is $0. In the main version, called pairs, earnings depend on those same terms.

| Model | Bias | Typical error | Coverage of 95% interval | Average interval width |
|---|---|---|---|---|
| No earnings history | −$4,364 | $4,408 | **0%** | $2,551 |
| Simple | −$314 | **$672** | 92.5% | $2,366 |
| Published | −$199 | $798 | 94.3% | $3,063 |
| Curved earnings | −$217 | $811 | 94.8% | $3,109 |
| Every pair (the right model) | −$19 | $936 | 96.0% | $3,695 |

Bias is known to within about $90. Coverage is known to about ±2.5 points, so 92.5% cannot be told apart from the 92% limit. Every model could be fitted in every study.

The other two versions of earnings are in [`results/model_reliability.json`](../results/model_reliability.json). The one clear difference is that the simple model becomes unreliable when earnings are curved: its bias is −$527 and its coverage 87.8%.

- **Leaving out past earnings is fatal.** The interval never held the truth, in any version.
- **Being somewhat wrong did little damage.** The published model has a real bias of about −$200, but that is small next to its typical error of $798, so its intervals still held the truth about as often as they should.
- **The right model was not the most accurate (exploratory).** Its bias is close to zero, but it relies on fewer people and varies more from study to study. The published model's typical error was $138 smaller (95% CI $91 to $190), and the simple model's $264 smaller ($188 to $338).
- **More accurate does not mean safer.** The simple model has the smallest typical error, yet it is the only one of the four whose coverage fell below 92% in any version.

## What an analyst should take from this

- Report the range across defensible models, not one number.
- Choosing by balance [is a safe default](balance-rule.md), though not the most accurate one.
- Check balance on important covariates even when the model leaves them out.
- Do not add every possible term by default. Extra terms remove some bias but make the answer less steady.
- All four defensible estimates are positive, but one interval includes zero and the others only just exclude it.

## Limits

- Good balance on measured things says nothing about unmeasured ones.
- The published model's estimate was known before the plan was written.
- These numbers come from a more fully converged fit than the main table in the README, so the published model shows +$1,593 here and +$1,590 there. All five estimates match scikit-learn run to full convergence.
- Five models and one dataset.
- The simulation is built from this dataset, with one way of deciding who is trained and the same effect for everyone. In other data, a too-simple model could do more harm.
