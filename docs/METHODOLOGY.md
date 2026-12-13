# When does the recommendation change?

Research and implementation notes · 13 December 2026 · baseline `29af98e`

ADI ranks options conditional on the supplied values, priorities and policy. A good agent can use it to ask a specific follow-up question. In the [supplier example](../examples/supplier.json), the question is **“Should quality carry more than half of the total weight?”** The answer changes the winner.

## A reproducible case with an exact answer

Run `python -m examples.robustness` from the checkout. The data are synthetic. Cost has a hard ceiling of 120. Quality uses the scale 60–100 and cost uses 80–120, inverted for preference. Quality and cost carry weights of 0.55 and 0.45.

| Supplier | Quality | Cost | Normalized quality | Normalized cost | Adjusted score | First-place share |
|---|---:|---:|---:|---:|---:|---:|
| Atlas | 96 | 108 | 0.90 | 0.30 | 0.6286 | 68.42% |
| Beacon | 76 | 88 | 0.40 | 0.80 | 0.5787 | 31.58% |
| Cedar | 99 | 140 | — | — | Excluded | — |

Let $q$ denote the weight on quality. The raw weighted scores are $0.30 + 0.60q$ and $0.80 - 0.40q$. Both suppliers have identical confidence inputs, so the common positive adjustment preserves their order. Atlas wins exactly when $q > 0.5$. At equality ADI returns both leaders and no unique winner.

The default four local weight changes keep Atlas ahead. The wider experiment draws 5,000 weight vectors using NumPy 2.2.6, seed 42 and concentration 20. This gives $q \sim \mathrm{Beta}(11,9)$ and the exact first-place share

$$P(q>1/2)=2^{-19}\sum_{k=0}^{10} {19 \choose k}=0.676197\ldots$$

The simulated share of 0.6842 differs by 0.80 percentage points. The Monte Carlo standard error under this model is about 0.66 percentage points. The example replays a winning vector for each supplier. The analytic calculation applies to this example only.

## Research behind the choices

| Source | Finding relevant to ADI | Design response |
|---|---|---|
| [Lahdelma & Salminen, Operations Research, 2001](https://doi.org/10.1287/opre.49.3.444.11220) | SMAA-2 studies the rank acceptability of alternatives across uncertain preferences. | Estimate first-place shares and mean ranks. ADI implements a narrower weight-only experiment. |
| [PySensMCDA 2.0, SoftwareX, 2026](https://doi.org/10.1016/j.softx.2026.102986) and [code](https://github.com/jwieckowski/pysensmcda) | A research toolkit already covers sampling, inverse weight analysis and robustness diagnostics. | Make the analysis directly replayable inside the same call used by an agent. Retain the selected scoring policy on every draw. |
| [Shih, Shyur & Hu, Operations Research and Decisions, 2026](https://doi.org/10.37190/ord/217844) | Changing comparison sets can move TOPSIS reference points. | Exclude infeasible rows before normalization. Offer fixed scales and fixed TOPSIS references. |
| [Ouzounis et al., Applied Sciences, 2026](https://doi.org/10.3390/app162010210) | In five benchmark problems, agreement between methods on LLM-generated inputs had a mixed relationship with expert agreement. | Keep evidence quality, local stability and preference sensitivity separate. Check the original observations and weights before acting. |

Other implementations help define the scope. [pyDecision](https://github.com/Valdecy/pyDecision) offers many ranking methods. [DecisionMatrix MCP](https://github.com/inity13/decisionmatrix-mcp) exposes deterministic ranking to agents. [mcdakit](https://github.com/aitmlouk/mcdakit) describes weight thresholds and fixed-scale rankings. These are documentation comparisons. No head-to-head performance or novelty claim follows from them.

## Scoring and interpretation

1. **Eligibility.** Built-in policies eliminate hard violations before calculating any data-dependent scales, distances or bonuses. A missing threshold value on an option fails that constraint. Excluded rows have zero score placeholders for audit purposes. Explicit `penalize` and `warn` modes relax hard constraints. Only choose them when the rules allow exceptions. Soft violations multiply the score by $(1-p)^k$ for penalty $p$ and count $k$.
2. **Scaling.** Linear scores use eligible extrema unless `bounds=[lo,hi]` is supplied. Values outside fixed bounds clip to the nearest end. A constant observed column scores 0.5. Cost criteria reverse the scale. Simple triangular sets use a weighted average of peaks, scaled to the support. Custom membership functions use a clipped-union centroid on a 500-point grid, scaled to the joint support (Gaussian tails at four standard deviations). Lower evidence confidence widens the input functions. No activation returns 0.5. Fuzzy labels describe raw magnitudes.
3. **Weights.** Explicit preferences override learned weights, which override criterion weights. Normalize the resulting nonnegative vector to sum to one. The output exposes `effective_weights`. Criteria should capture distinct trade-offs. Correlated or overlapping criteria can count the same benefit twice.
4. **Aggregation.** Weighted sum fills missing entries with zero. TOPSIS fills them with 0.5 and uses Euclidean distances on weighted coordinates. With `fixed_ideals=true`, supply `topsis_enabled=true` and a fixed scale for every criterion. The weighted references are zero and the weight vector. Otherwise TOPSIS uses observed extrema. Coincident references and zero distances give 0.5. Contribution percentages describe the weighted inputs before distance scoring and policy modifiers.
5. **Evidence.** A cell uses explicit confidence, then mean source quality, then 0.5. In cell mode ADI multiplies the normalized input by that value. Otherwise it applies the configured confidence adjustment after policy modifiers. Option confidence is one minus the weighted deficits, clipped to [0,1]. Present deficits equal the uncertainty factor times missing quality. Missing deficits use the missingness factor. The post-score multiplier is one minus the uncertainty factor times the confidence deficit. Thus the uncertainty factor enters twice for present observations. These are heuristics. The overall confidence averages eligible options. The data quality report covers all submitted cells, including exclusions.
6. **Outcomes.** Compare scores rounded to 12 decimals. Ties share competition rank (1, 1, 3). The status is `ranked`, `tie` or `infeasible`. Consume `best_option` only for `ranked`. For a tie, ask about the trade-off. When infeasible, inspect the constraint reports. Counterfactuals change one observed raw value by ±20% of its magnitude and replay the decision. They show feasible rank changes only. They are illustrative scenarios, without any guarantee of minimality or causality.

## Local and sampled sensitivity

- **Local order.** Change one weight by ±10% relative to itself (configurable), then renormalize. Count the fraction of all $2m$ trials preserving every pairwise relation, including ties. No eligible rows gives 0 and a single eligible row gives 1, with a warning that analysis was skipped.
- **Local winner.** For a unique leader, `winner_stability` is the fraction of changes to positive effective weights that preserve that same leader strictly in first place. A new tie counts as a loss. Zero weights from preferences stay zero and contribute no winner checks. The full-order measure retains its original denominator. `winner_checks` gives the number of trials. `winner_changes` lists the criterion, relative direction and resulting leaders of each failed trial. A tied or infeasible baseline gives null winner stability. A single eligible option gives 1 by convention. In these three cases the winner check count is zero.
- **Joint.** Set `weight_sampling` to opt in. With effective positive weights $w$ and concentration $c$, draw from $\mathrm{Dirichlet}(cw)$. Zero-weight criteria stay zero. Defaults are 1,000 draws, concentration 20 and seed 0. Larger concentration makes draws closer to the specified weights. Use multiple concentrations when the appropriate spread is unclear. Inputs, evidence and constraints are held fixed. Tied leaders split one first-place credit and tied ranks use the average occupied position. The example weights are the first strict wins observed for each option. Reproducibility requires the same inputs, criteria order, profile, policy, seed and numerical environment.

A share measures sensitivity to the assumed preferences. It cannot establish the probability of real-world success. The default concentration is illustrative. A high stability score can coexist with poor evidence. Fixed references help isolate baseline scores under the balanced policy. The relative variance and exploration modifiers still depend on the comparison set.

## Next validation milestones

1. Publish versioned decision fixtures with expert rankings and source permissions. Report Kendall's tau-b, top-choice agreement, ties and infeasibility separately. Compare against identical inputs in independent implementations.
2. Separate uncertain measurements from uncertain weights. Require documented intervals or joint samples and test correlated observations. Check how results change when each source is removed.
3. Test an agent interface that requests the most consequential missing input. Measure unnecessary questions, incorrect recommendations and abstentions on held-out tasks before enabling autonomous actions.
4. Reconcile package version 0.1.1 with the historical citation and tag v1.0.1 before a public release. Preserve the metadata of the existing archived release.
