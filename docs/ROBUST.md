# Robust decisions in ADI 2.0

A supplier may be cheaper, faster or more reliable. If the user has not said which matters most, how much could you lose by choosing now? ADI measures that gap on a fixed utility scale. A gap of 0.18 means 18 utility points out of 100. It is neither a failure probability nor a confidence score.

## Run the example

From a checkout, install the CLI with `python -m pip install -e ".[cli]"`. Run `adi robust examples/regret.json` for JSON diagnostics or `python -m examples.regret` for the two possible answers. Download [playground.html](playground.html) and open it in a browser to edit the same example locally. The demo needs no server, external scripts or API key. Its export works with `adi robust plan.json`.

| Supplier | Economy | Quality | Speed | Worst loss | Most costly comparison |
|---|---:|---:|---:|---:|---|
| Atlas | 95 | 50 | 70 | 48 | Cedar on quality |
| Beacon | 80 | 80 | 80 | 18 | Cedar on quality |
| Cedar | 55 | 98 | 85 | 40 | Atlas on economy |

The three hypotheses each put all weight on one criterion. Under a budget of 18 points Beacon qualifies. At 10 points ask whether the economy weight is at least 50%. Yes leaves Atlas. No leaves quality and speed, where Cedar wins both. The initial prior masses are 40%, 35% and 25%. They describe hypotheses about the user, separate from the criterion weights within each hypothesis.

```python
from pathlib import Path
from adi.robust import Plan, analyze, answer

plan = Plan.model_validate_json(Path("examples/regret.json").read_bytes())
result = analyze(plan)
assert result.best_option == "Beacon"
plan.regret_budget = 0.10
question = analyze(plan).query
assert question.criterion == "economy"
posterior = answer(plan, question, at_least=False)
assert analyze(posterior).best_option == "Cedar"
```

## Model the problem

- Supply fixed `curves` as ordered pairs of raw measurements and utility in [0,1]. Input coordinates must increase, utility must be monotone. A cost curve can decrease, e.g. `[[0,1],[50,0.8],[100,0]]`. Out-of-domain values raise a validation error. Elicit weights against the full swing of each scale.
- Every `world` must specify identical option and criterion keys. A cell holds a number, a closed interval such as `[75,85]`, or explicit `null`. Represent shared uncertainty, such as a transport delay affecting multiple suppliers, as a joint world. Interval endpoints inside a world can vary independently.
- Use `limits` for hard constraints in raw units. For example, `{"cost":[null,120]}` excludes an option whose highest possible cost exceeds 120 in any world. Missing readings block the analysis before screening.
- Each profile's nonnegative weights sum to one. Within each family, world probabilities and profile probabilities must be positive and sum to one. The two families are independent. The solver considers every combination, including low-probability cases.
- A criterion with zero weight everywhere cannot establish dominance. `dominated_by` reports certain dominance in utility space. `witnesses` reports the world, profile and rival for each maximum gap. At zero loss the witness can be the option itself.
- With point utilities, `expected_utility` gives the Bayesian alternative for each option. Maximizing it favors average performance under the stated prior. `world_evpi` measures the expected gain of learning the scenario perfectly. A query's `expected_gain` is the expected improvement from a truthful answer. These fields are null when nondegenerate intervals leave the expectation unspecified.
- `observe(plan, {"normal":0.8,"delay":0.1})` updates a two-world plan using likelihoods of an observation. `answer(..., error_rate=0.1)` allows noisy responses. With nonzero error, both sides retain support and minimax may repeat the question. Hosts should bound retries or request review. An exact answer can eliminate profiles.
- Costs and the budget use the same normalized utility scale. The solver compares one-step worst-case reductions after subtracting `question_cost` and `verification_cost`. The latter prices perfect scenario identification. Requests for missing values or narrower intervals are diagnostic and carry no promised reduction. The expected gain breaks ties between questions.

## Release to an agent

`analyze` and the CLI provide host diagnostics. Use `guarded(plan, case, baseline="current")` for evidence-aware release. The host supplies the plan and the [operating case](GOVERNANCE.md), including its register, lineage, constraints and policy. Keep a copy of the exact inputs, answers and responses. The returned digests identify the plan with its baseline and the underlying governance record. A digest by itself cannot authenticate the original source.

| Action | Host behavior |
|---|---|
| DECIDE | Only release the non-null option when both checks agree. |
| ASK | Present the weight threshold and obtain an explicit answer. |
| VERIFY | Resolve unsupported evidence, missing readings or measurement uncertainty. |
| ABSTAIN | Hold the recommendation for review, including ties and policy disagreements. |

The guarded interface checks all evidence cells and requires the submitted measurements to lie inside the named baseline. Additional scenarios are host assumptions. Replicate hard limits in the plan so infeasible rivals leave the regret calculation. The gate also checks the selected option against the case's hard value thresholds across all worlds. The operating policy remains independent of elicited preferences. An answer can trigger abstention when the organization would choose differently.

Start the [standalone example](../examples/robust_agent.py) with `python -m pip install -e ".[api]"` and `uvicorn examples.robust_agent:app`. The synthetic operating case includes an extra lab observation and turns off weight sampling to isolate the evidence and preference checks. POST to `/robust` with `{"answers":[]}` for the first question. Replay the history with `{"answers":[false]}` for Atlas or `{"answers":[true]}` for abstention. The caller cannot supply a policy, plan or evidence register. The host must authenticate respondents and manage sessions before exposing a service.

## Migration

The original `decide`, `govern`, fuzzy memberships, TOPSIS and sensitivity tools remain available. The robust engine uses monotone, additive utilities. Keep nonmonotone fuzzy desirability transformations in the original path. Version 2 changes the legacy risk and exploration modifiers. Existing policy parameter names still parse, but scores, margins and reviews can change. Preserve the generating version for historic replay. Re-evaluate policy thresholds before switching. The [research draft](PAPER.md) gives equations, benchmark results and limitations.
