# How much does the answer depend on the propensity model?

**Status: real data done, simulation still to come.**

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
4. **Coverage in the simulation:** not tested yet.

## What an analyst should take from this

- Report the range across defensible models, not one number.
- Check balance on important covariates even when the model leaves them out.
- All four defensible estimates are positive, but one interval includes zero and the others only just exclude it.

## Limits

- Good balance on measured things says nothing about unmeasured ones.
- The published model's estimate was known before the plan was written.
- These numbers come from a more fully converged fit than the main table in the README, so the published model shows +$1,593 here and +$1,590 there. All five estimates match scikit-learn run to full convergence.
- Five models and one dataset.
