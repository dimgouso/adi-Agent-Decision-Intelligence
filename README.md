# ADI — Agent Decision Intelligence

**Choose an option, ask a question, verify evidence or abstain.**

[![CI](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/dimgouso/adi-Agent-Decision-Intelligence?sort=semver)](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/releases)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)

ADI is a Python decision engine for applications and AI agents. Give it alternatives, criteria, evidence and rules. It returns an auditable ranking, flags ties and infeasible decisions, and can replay different priorities without calling an LLM.

## ADI 2.0 · How much could a decision cost you?

Three suppliers lead on different criteria. Choosing Beacon costs at most **18 points** against the best supplier for each possible priority. If the acceptable loss is 10 points, ADI asks whether economy carries at least half the weight. The answer changes which supplier it chooses.

[Download the interactive example](docs/playground.html) using GitHub’s download button and open it locally. Try a 10-point budget, widen the measurement range or clear one score. Export the plan to reproduce the decision in Python.

```sh
python -m pip install -e ".[cli]"
adi robust examples/regret.json
python -m examples.regret
```

[Robust decision guide](docs/ROBUST.md) · [Agent API example](examples/robust_agent.py) · [Research draft](docs/PAPER.md) · [Benchmark results](benchmarks/results/routing.json)

The new engine uses fixed utility curves, Pareto screening and minimax regret over joint scenarios and preference profiles. It can update priors from evidence or user answers. Only the guarded path also requires evidence-backed agreement with the operating policy.

**What held up in testing?** The revised policies ranked no dominated alternative first on a 4,235-pair grid per policy. Across 17 held-out tasks from published RouterBench and LLMRouterBench tables, expected utility had lower mean regret than static minimax in both suites. Asking simulated users matched the known-weight baseline at greater model cost than the prior-based rule. This measures task-level model selection. Prompt-level performance remains untested.

## A decision that looks stable

Atlas offers higher quality. Beacon costs less. Cedar exceeds the budget. At 55% weight on quality, **Atlas wins all four local sensitivity checks**. Broader changes in priorities tell a different story.

| Supplier | Score | First place across 5,000 weight draws |
|---|---:|---:|
| Atlas | 0.6286 | 68.42% |
| Beacon | 0.5787 | 31.58% |
| Cedar | Excluded | — |

This synthetic example has an exact tipping point. Beacon wins when cost carries more than half the weight. The shares depend on the assumed distribution of priorities. [Read the derivation, sources and limitations](docs/METHODOLOGY.md) or inspect the [input JSON](examples/supplier.json).

## When should an agent withhold the recommendation?

The optional [ADI Governance module](docs/GOVERNANCE.md) checks each submitted value against a host-controlled source register. In the supplier example, the ranking favors Atlas, but its quality claim has no supporting measurement. The governed response withholds the winner and identifies what to check.

```json
{
  "status": "request_evidence",
  "best_option": null,
  "reasons": ["Atlas/quality: unsupported", "Insufficient supported measurements"]
}
```

This excerpt comes from [the governed case](examples/governed.json). The full report includes evidence coverage, conflicting sources, alternative outcomes and the value of resolving one measurement. Named reviews produce a separate record linked to the original. The [synthetic benchmark](docs/GOVERNANCE.md#synthetic-stress-test) shows both prevented errors and the limits of relying on one source.

## Do two sources give two confirmations?

A bulletin and a dashboard both copy the same lab sheet. With [source independence](docs/GOVERNANCE.md#source-independence) enabled, ADI follows the dependencies declared by the host and counts **one** confirmation. If the original claim came from that sheet too, neither copy can corroborate it.

Run `python -m examples.source_independence` to see how a [simulated independent tally](examples/source_independence.py) changes the result. The [paired experiments](benchmarks/README.md#6-can-two-publishers-confirm-the-same-claim) show what happens when the source declarations are wrong.

## Does a change in second place matter?

Two panels each award 100 points. Atlas stays first in every local weight check. Beacon and Cedar trade places. The full order is stable in **0 of 4** checks and the winner in **4 of 4**.

| Decision to make | Policy setting | Result |
|---|---|---|
| Publish the full order | `stability_scope="ranking"` (default) | Request review |
| Select one finalist | `stability_scope="winner"` | Recommend Atlas |
| Select one finalist with an incomplete point total | Winner with `expected_totals` | Request evidence |

Run [the panel example](examples/winner_stability.py) with `python -m examples.winner_stability`. A stable winner can still be based on incorrect inputs. [Choose a review policy](docs/GOVERNANCE.md#choosing-a-stability-scope) and check the [shared-error experiments](benchmarks/README.md#5-when-should-a-lower-rank-change-trigger-review).

## Checks against public data

Across 405 decision matrices, ADI scores agreed with PyMCDM and pyDecision within 10⁻¹² after matching normalization. In a separate test on 393 held-out public ballots, using other public votes alone recovered the favorite more often than ADI with equal jury and public weights (30.5% vs 17.8% for weighted sum).

[Explore the real cases, evidence checks and reproducible results](benchmarks/README.md).

## Install

From source:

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
- This is an alpha development branch. [Review behavior changes](CHANGELOG.md) before upgrading.

## LLM Agent Integration

For controlled workflows use [the governed adapter or MCP server](docs/GOVERNANCE.md#integrating-agents) with a host-supplied policy. The following example provides ordinary ranking only.

```python
from adi import call_adi_tool, get_openai_tools

tools = get_openai_tools()

# Pass `tools` to your OpenAI client.
# When the model calls `adi_decide`, route the arguments here:
result = call_adi_tool(tool_arguments)
```

## CLI And API

CLI:

```bash
python -m pip install -e ".[cli]"
adi validate examples/supplier.json
adi decide --input examples/supplier.json
adi decide --input examples/supplier.json --policy risk_averse
```

API:

```bash
python -m pip install -e ".[api]"
uvicorn adi.interfaces.api:app --reload
```

Key endpoints:

- `GET /health`
- `POST /decide`
- `GET /policies`
- `GET /policies/{policy_name}`

## Core Features

- **Policies**: `balanced`, `risk_averse`, and `exploratory`
- **Constraints**: hard elimination or soft penalties
- **Sensitivity**: robustness checks under weight perturbation
- **Confidence handling**: explicit per-value confidence or evidence-derived confidence
- **Feedback**: accept, reject, or override actions update user profiles
- **Typed schemas**: Pydantic models for request and response contracts

## Development

Run the full local verification suite:

```bash
pip install -e ".[dev]"
ruff check adi/
pytest
python -m build
twine check dist/*
```

## Release And Publishing

- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Publishing guide: [docs/PUBLISHING.md](docs/PUBLISHING.md)
- GitHub Releases: [github.com/dimgouso/adi-Agent-Decision-Intelligence/releases](https://github.com/dimgouso/adi-Agent-Decision-Intelligence/releases)

## License

MIT
