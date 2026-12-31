# Is "pick the best-balanced model" a good rule?

**Yes, as a safe default.** In 400 simulated studies with a true effect of $0, choosing the model that made the groups most alike gave 95% intervals that held the truth 94.5% of the time. It was not the most accurate choice, but it never made a bad one.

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

## Limits

- One simulated setting, built from one dataset.
- 400 studies pin coverage down to about ±2.5 points.
- The rule judges balance only on measured covariates, and every simulated study has all the important ones measured.
