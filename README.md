# ADI — Agent Decision Intelligence

**Choose an option, ask a question, verify evidence or abstain.**

[![CI](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/dimgouso/adi-Agent-Decision-Intelligence?sort=semver)](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/releases)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)

ADI helps Python applications and AI agents decide when they have enough information to act. It ranks alternatives, shows what could change the winner and checks whether the evidence supports a recommendation. All calculations run locally without an LLM or API key.

```bash
python -m pip install "adi-decision==2.0.0"
```

Requires Python 3.11 or later. Import the package as `adi`. Add `[cli]` for the command line or `[api]` for FastAPI.

## What can ADI do?

| Question | How ADI answers it |
|---|---|
| Which options meet our requirements? | Apply hard limits or soft penalties, then rank with weighted sums or TOPSIS. Model terms such as “acceptable” with fuzzy membership functions. |
| Would a different priority change the winner? | Compare policies, replay what-if scenarios and sample weights. Inspect winner stability separately from changes lower in the ranking. |
| How much could we lose by acting now? | Screen for Pareto dominance and minimize worst-case regret across the scenarios, measurement intervals and preference profiles you supply. See the rival and scenario behind each worst case. |
| Which question is worth asking? | Compare the benefit of clarifying a weight or verifying a scenario against its cost. Update prior probabilities with answers or observations. |
| Are the sources independent? | Check claims against a source register, flag conflicts and trace shared origins. Save audit records for replay and review. |
| Can an agent act on this result? | Use `guarded` to check the recommendation against both evidence and policy. It returns `DECIDE`, `ASK`, `VERIFY` or `ABSTAIN`. |

Use the typed Python API, CLI, FastAPI, OpenAI and Anthropic tool schemas or the governed MCP server. The [agent example](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/examples/robust_agent.py) shows how to keep policy and evidence under host control.

## ADI 2.0 · How much could a decision cost you?

Beacon scores 80 out of 100 on economy, quality and speed. Atlas scores 95 on economy and Cedar scores 98 on quality. If only one criterion matters and you do not know which, Beacon trails the best supplier by at most **18 points**. With a 10-point limit, ADI asks whether economy carries at least half the weight. In this example, a yes selects Atlas and a no selects Cedar.

[Download the interactive example](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/playground.html) using GitHub’s download button and open it locally. Try a 10-point budget, widen the measurement range or clear one score. Export the plan to reproduce the decision in Python.

```sh
git clone https://github.com/dimgouso/adi-Agent-Decision-Intelligence.git
cd adi-Agent-Decision-Intelligence
python -m pip install -e ".[cli]"
adi robust examples/regret.json
python -m examples.regret
```

[Robust decision guide](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/ROBUST.md) · [Agent API example](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/examples/robust_agent.py) · [Research draft](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/PAPER.md) · [Benchmark results](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/benchmarks/results/routing.json)

The new engine uses fixed utility curves, Pareto screening and minimax regret over joint scenarios and preference profiles. It can update priors from evidence or user answers. Only the guarded path also requires evidence-backed agreement with the operating policy.

**What held up in testing?** The revised policies ranked no dominated alternative first on a 4,235-pair grid per policy. Across 17 held-out tasks from published RouterBench and LLMRouterBench tables, expected utility had lower mean regret than static minimax in both suites. Asking simulated users matched the known-weight baseline at greater model cost than the prior-based rule. This measures task-level model selection. Prompt-level performance remains untested.

## A decision that looks stable

Atlas offers higher quality. Beacon costs less. Cedar exceeds the budget. At 55% weight on quality, **Atlas wins all four local sensitivity checks**. Broader changes in priorities tell a different story.

| Supplier | Score | First place across 5,000 weight draws |
|---|---:|---:|
| Atlas | 0.6286 | 68.42% |
| Beacon | 0.5787 | 31.58% |
| Cedar | Excluded | — |

This synthetic example has an exact tipping point. Beacon wins when cost carries more than half the weight. The shares depend on the assumed distribution of priorities. [Read the derivation, sources and limitations](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/METHODOLOGY.md) or inspect the [input JSON](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/examples/supplier.json).

## When should an agent withhold the recommendation?

The optional [ADI Governance module](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/GOVERNANCE.md) checks each submitted value against a host-controlled source register. In the supplier example, the ranking favors Atlas, but its quality claim has no supporting measurement. The governed response withholds the winner and identifies what to check.

```json
{
  "status": "request_evidence",
  "best_option": null,
  "reasons": ["Atlas/quality: unsupported", "Insufficient supported measurements"]
}
```

This excerpt comes from [the governed case](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/examples/governed.json). The full report includes evidence coverage, conflicting sources, alternative outcomes and the value of resolving one measurement. Named reviews produce a separate record linked to the original. The [synthetic benchmark](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/GOVERNANCE.md#synthetic-stress-test) shows both prevented errors and the limits of relying on one source.

## Do two sources give two confirmations?

A bulletin and a dashboard both copy the same lab sheet. With [source independence](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/GOVERNANCE.md#source-independence) enabled, ADI follows the dependencies declared by the host and counts **one** confirmation. If the original claim came from that sheet too, neither copy can corroborate it.

Run `python -m examples.source_independence` to see how a [simulated independent tally](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/examples/source_independence.py) changes the result. The [paired experiments](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/benchmarks/README.md#6-can-two-publishers-confirm-the-same-claim) show what happens when the source declarations are wrong.

## Does a change in second place matter?

Two panels each award 100 points. Atlas stays first in every local weight check. Beacon and Cedar trade places. The full order is stable in **0 of 4** checks and the winner in **4 of 4**.

| Decision to make | Policy setting | Result |
|---|---|---|
| Publish the full order | `stability_scope="ranking"` (default) | Request review |
| Select one finalist | `stability_scope="winner"` | Recommend Atlas |
| Select one finalist with an incomplete point total | Winner with `expected_totals` | Request evidence |

Run [the panel example](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/examples/winner_stability.py) with `python -m examples.winner_stability`. A stable winner can still be based on incorrect inputs. [Choose a review policy](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/GOVERNANCE.md#choosing-a-stability-scope) and check the [shared-error experiments](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/benchmarks/README.md#5-when-should-a-lower-rank-change-trigger-review).

## Checks against public data

Across 405 decision matrices, ADI scores agreed with PyMCDM and pyDecision within 10⁻¹² after matching normalization. In a separate test on 393 held-out public ballots, using other public votes alone recovered the favorite more often than ADI with equal jury and public weights (30.5% vs 17.8% for weighted sum).

[Explore the real cases, evidence checks and reproducible results](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/benchmarks/README.md).

## Install from source

```bash
git clone https://github.com/dimgouso/adi-Agent-Decision-Intelligence.git
cd adi-Agent-Decision-Intelligence
python -m pip install -e .
python -m examples.robustness
python -m examples.governance
```

With development tooling:

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from adi import DecisionRequest, WeightSampling, decide
from adi.schemas.decision_request import Criterion, Option, OptionValue

request = DecisionRequest(
    options=[
        Option(
            name="Supplier A",
            values=[
                OptionValue(criterion_name="cost", value=100),
                OptionValue(criterion_name="quality", value=0.80, confidence=0.95),
            ],
        ),
        Option(
            name="Supplier B",
            values=[
                OptionValue(criterion_name="cost", value=85),
                OptionValue(criterion_name="quality", value=0.68, confidence=0.70),
            ],
        ),
    ],
    criteria=[
        Criterion(name="cost", weight=0.45, direction="cost"),
        Criterion(name="quality", weight=0.55, direction="benefit"),
    ],
    policy_name="balanced",
    weight_sampling=WeightSampling(samples=1000, concentration=20, seed=42),
)

output = decide(request)

print(output.status, output.best_option, output.leaders)
print(output.sensitivity.winner_stability, output.sensitivity.winner_changes)
if output.weight_robustness:
    print(output.weight_robustness.first_place_share)
for item in output.ranking:
    print(item.option_name, item.score, item.confidence)
```

### Reading the result

- **ranked** gives one eligible winner. Check the evidence and replay alternative weights in `weight_robustness.example_winning_weights` through `WeightProfile`.
- **tie** returns all joint leaders. **infeasible** returns none. Both return `best_option=None`. Always check the status before acting.
- Omit `weight_sampling` for deterministic scoring and local sensitivity alone. Use fixed criterion `bounds` and TOPSIS `fixed_ideals` when you have defensible reference scales.
- ADI is classified as alpha software. [Review behavior changes](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/CHANGELOG.md) before upgrading.

## LLM Agent Integration

For controlled workflows use [the governed adapter or MCP server](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/GOVERNANCE.md#integrating-agents) with a host-supplied policy. The following example provides ordinary ranking only.

```python
from adi import call_adi_tool, get_openai_tools

tools = get_openai_tools()

# Pass `tools` to your OpenAI client.
# When the model calls `adi_decide`, route the arguments here:
result = call_adi_tool(tool_arguments)
```

## CLI and API

From the repository root, try the CLI.

```bash
python -m pip install -e ".[cli]"
adi validate examples/supplier.json
adi decide --input examples/supplier.json
adi decide --input examples/supplier.json --policy risk_averse
```

To start the API locally, run the following commands.

```bash
python -m pip install -e ".[api]"
uvicorn adi.interfaces.api:app --reload
```

The default API exposes these endpoints.

- `GET /health`
- `POST /decide`
- `GET /policies`
- `GET /policies/{policy_name}`

## Policies and feedback

Choose `balanced`, `risk_averse` or `exploratory` and inspect the effect of confidence and missing values on the scores. Use `feedback` to update a preference profile after a user accepts, rejects or overrides a result.

**Upgrading to 2.0** — Risk and exploration scoring changed. Recheck margins and policy thresholds before deployment. Replay historical decisions with their original version.

## Development

Run the full local verification suite.

```bash
pip install -e ".[dev]"
ruff check adi/
pytest
python -m build
twine check dist/*
```

## Releases and publishing

- Changelog: [CHANGELOG.md](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/CHANGELOG.md)
- Publishing guide: [docs/PUBLISHING.md](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/blob/main/docs/PUBLISHING.md)
- GitHub Releases: [github.com/dimgouso/adi-Agent-Decision-Intelligence/releases](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/releases)

## License

MIT
