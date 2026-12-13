# ADI Governance

**What evidence would change the recommendation?** In the [synthetic procurement case](../examples/governed.json), quality 88 favors Beacon and 96 favors Atlas. The caller claims 96 with confidence 0.9. The source register lacks that measurement. ADI asks for it before issuing a recommendation.

## Three ways to run it

From a checkout with the CLI installed, run the demonstration, the benchmark or a single case.

```bash
python -m examples.governance
python -m examples.governance_benchmark
adi govern examples/governed.json --record pending-evidence.json
adi replay pending-evidence.json
```

The example demonstration simulates a human decision entirely in memory. The CLI writes a sensitive record only when asked. Give each record a new filename.

```python
from pathlib import Path
from adi.governance import Case, Observation, govern

case = Case.model_validate_json(Path("examples/governed.json").read_bytes())
first = govern(case.request, case.config)
assert first.public_result()["best_option"] is None
print(first.report.status, first.report.priorities[0])

# In production, a trusted operator or connector supplies this measurement.
case.config.observations.append(Observation(
    option="Atlas", criterion="quality", source="Lab-QA-47", revision="1",
    origin="IndependentLab", quality=0.9, value=96,
))
pending = govern(case.request, case.config)
assert pending.report.status == "review_required"
pending.save(Path("pending-review.json"))
print(pending.digest)
```

At 68.42% first-place share in the example, the winner falls short of the configured 80% stability requirement. A reviewer can inspect the ranking, assumptions, sources and alternatives in the private record. Only a pending review can receive an approve or reject event.

```bash
adi review pending-review.json --reviewer "Example reviewer" --action reject \
  --reason "Confirm priorities with the buyer first" --output reviewed.json
adi replay reviewed.json
```

Keep a separately protected copy of the receipt printed at creation. Use `adi replay reviewed.json --digest DIGEST` to check against that copy. The files include source information, raw inputs, context, the effective scoring and governance policies, case version, sampling settings, software versions, provisional ranking and review metadata. Store them in a private directory outside the repository. A SHA-256 digest detects changes against a trusted receipt. Someone able to change both can replace the record. The local CLI records the name provided. Authentication, access controls, retention and enforcing a single final review belong to the host application.

## Release contract

Consume **only** `record.public_result()` for an action. `record.ranking` is the provisional numerical ranking for auditors. The opt-in wrapper leaves the ordinary `decide()` API unchanged.

| Status | Meaning | Next action |
|---|---|---|
| `request_evidence` | Critical evidence missing, weak, contradicted or below coverage requirements | Resolve the gaps and submit a new case |
| `infeasible` | No eligible options remain | Check the requirements |
| `tie` | No unique leader | Clarify priorities |
| `review_required` | Evidence gates passed, but the margin, stability or operator policy requires review | Inspect the private snapshot |
| `recommended` | Unique eligible winner passed the gates | Use the released recommendation |
| `approved` / `rejected` | A named decision was recorded separately | Only approval releases the provisional winner |

The public result exposes candidate names in hypothetical probes, source identifiers, revision labels and diagnostic values. Only `recommended` and `approved` expose a non-null `best_option`. Consider which fields are suitable for your audience before forwarding them. The library never executes a purchase or other external action.

### Choosing a stability scope

Keep the default `ranking` scope if the order determines multiple awards, a shortlist or publication. For a single selection, the host can use the following policy from [the two-panel example](../examples/winner_stability.py).

```json
{
  "version": "panels-winner-1",
  "stability_scope": "winner",
  "expected_totals": {"panel_a": 100, "panel_b": 100}
}
```

- **Ranking** requires at least `min_stability` of local checks to preserve the entire order.
- **Winner** requires the same unique leader in **every** local check. A single loss or new tie triggers human review even when the average exceeds `min_stability`. Changes among runners-up alone do not trigger this rule. Both scopes retain the evidence gates, hard constraints, margin requirement, named review policy and `min_stability` threshold for sampled first-place share when enabled.
- Both report `metrics.local_stability` for the whole order, `metrics.winner_stability` for first place and `metrics.stability_scope` for the gate. Auditors can inspect the detailed changes under `record.ranking.sensitivity.winner_changes`. The governed public result omits this list.
- **Expected totals** are optional in either scope. Use only a total known independently of the submitted measurements, for instance a fixed point allocation. ADI sums raw values across all submitted options including excluded ones, using the decimal representations of validated numbers with exact equality. Prefer integer units. Missing entries or a mismatched sum force `request_evidence` even if individual observations agree. Per-cell tolerances do not relax this check. A correct total cannot verify who earned which points.
- The [fault tests](../benchmarks/README.md#5-when-should-a-lower-rank-change-trigger-review) show that winner-only review can release more incorrect choices when the register repeats the input error. Where attribution matters, verify the option identifiers and require corroboration from genuinely independent origins. Keep full-order review if the application needs it.

New records use schema 3. The receipt covers the declared lineage and per-cell diagnostics along with the scoring and review policies. Schema 1 and 2 records remain verifiable and reviewable under their original rules. Historical records omit fields introduced after their schema version. To apply a new policy, create a separate decision and retain the original receipt.

### Source independence

Two reports can agree because both copied a single measurement. Use `config.lineage` when you can identify the upstream inputs. It is optional. With no graph, the existing policy counts distinct `origin` labels and the check's `independence` field is null.

For example, consider two publishers reproducing a lab sheet and a separate inspector recording the same quantity. The host can inspect their shared inputs before registering them.

```python
from adi.governance import GovernanceConfig, SourceLineage

lineage = SourceLineage(
    parents={
        "lab-sheet": [],
        "wire": ["lab-sheet"],
        "publisher-a": ["wire"],
        "publisher-b": ["lab-sheet"],
        "inspector": [],
        "vendor": [],
    },
    claim_origins={"quality": "vendor"},
)
assert lineage.shared_roots("publisher-a", "publisher-b") == ["lab-sheet"]
assert lineage.shared_roots("publisher-a", "inspector") == []
assert lineage.shared_roots("publisher-a", "unregistered") is None
config = GovernanceConfig(
    policy={"version": "verification-1", "required_origins": {"quality": 2}},
    lineage=lineage,
)
```

Supply observations using these exact origin identifiers. For one option's quality, the two publishers together contribute one confirmation. Adding a matching inspector gives two. If the vendor instead supplied the lab sheet, declare that dependency too. The publishers would then share the claim's origin and contribute zero confirmations. [Run a complete two-panel example](../examples/source_independence.py) with `python -m examples.source_independence`.

**Declaring the graph**

- Each key is a case-sensitive origin ID. Its list contains direct upstream origins. Use an empty list only for a verified primary input. Omit an observation's origin from the map if its provenance is unknown. That origin contributes no support. An explicit empty map therefore credits no one. Cycles, missing parent definitions, duplicate parents and undefined claim origins are invalid.
- Enter optional `claim_origins` by criterion when the submitted values themselves come from a known source. The specified origin applies to every option on that criterion. For multiple upstream inputs, define a composite node listing them. Omission checks dependence among observations only. An empty result from `shared_roots` means the declared primary inputs are disjoint. It cannot establish statistical independence.
- The graph applies to the whole case. Assign distinct origin IDs to different data collection events when dependencies change. Keep the upstream links accurate across revisions. Identical numbers, different URLs and different publication dates alone cannot establish provenance.

**Counting confirmations**

For each option and criterion, ADI follows the declared dependencies to their primary inputs. It groups observed origins connected through any shared input, including indirect connections. If a third observation combines A and B, those three observations count as one group for that cell. An unused composite in the graph cannot connect them. This conservative rule can undercount separate measurements when a combined report is present.

A group overlapping the claim is excluded in full. Among the remaining groups each matching group contributes once, at the lowest quality of its observations. ADI averages these group qualities for scoring. A contradiction removes the entire group and blocks release. Disagreement from an unknown or claim-linked source also blocks release, even though that source cannot contribute positive support. The agreement ratio covers eligible groups only. Check the decision status before interpreting it.

In lineage mode, missing measurements and failure to meet the independent group floor require evidence for every assessed cell, even with relaxed coverage. The usual eligibility, quality, coverage and review rules still apply. The effective floor is the greater of `min_origins` and the criterion's `required_origins` setting.

| Field in a check | Meaning |
|---|---|
| `supporting_origins` / `required_origins` | Credited groups and required minimum |
| `independence.distinct_origins` | Distinct registered origin labels for this cell |
| `independence.unknown_origins` | Labels missing from the graph |
| `independence.lineage_groups` | Connected groups of known origins before exclusions |
| `independence.claim_checked` / `claim_linked_groups` | Whether the host supplied the claim origin and how many groups share its inputs |
| `independence.excluded_conflict` | An excluded source contradicted the claim |

The host controls the graph and can inspect `lineage.roots()` privately. Public checks expose counts and the existing observation source and revision IDs. Agents cannot provide graph edits through the governed measurement interface. A false declaration that copies are independent can still produce an incorrect recommendation. See the [paired controls](../benchmarks/README.md#6-can-two-publishers-confirm-the-same-claim).

### Trust boundary

The host controls the case, register, approved sources, units, weights, constraints, sampling and policy. Agent-provided confidence or references cannot create support. ADI matches structured measurements with a trusted register. Operators must verify the documents, transcription, current revisions and upstream dependencies used to build the graph. No network lookup, document extraction or verification of authorship occurs.

- Require a version string for each governance policy. Record a new version when thresholds change. A frozen profile can be supplied as explicit `preferences`. Live profile IDs and relaxed hard-constraint modes are rejected. The wrapper supports built-in scoring policies and stores their resolved parameters for replay.
- The register matches exact option and criterion names. Each observation includes a canonical source identifier, revision, origin, numeric value and assessed quality. Values use the same units as the corresponding request cell. Only include applicable versions. An outdated observation may cause a conflict.
- Set `tolerances` in **absolute raw units** per criterion. Default zero. Crossing a mandatory eligibility threshold always counts as disagreement. Multiple agreeing records from one origin count once, at their minimum quality. A conflicting origin supplies no support. A conflict in any assessed cell blocks release.
- The defaults require complete coverage, one origin, minimum mean quality 0.70, a lead of at least 0.02 and stability of at least 0.80. These are illustrative policy choices. Set `required_origins` to e.g. `{"quality": 2}` for mandatory corroboration of that criterion or `min_origins` for every criterion. Counts use the stricter floor. Apply `require_review=true` to route every otherwise releasable decision to a reviewer.
- Coverage is the unweighted fraction of supported cells across eligible options and critical cells on excluded options. Hard numeric constraint inputs, explicit `critical_criteria` and criteria with `required_origins` are mandatory even if `min_coverage` is relaxed. Quality averages supporting origin quality (group quality in lineage mode) per cell, assigning zero to unsupported cells without a match. Agreement averages the fraction of examined origins matching a claim over cells with observations and a claim. A single matching origin can give agreement 1.0.
- ADI recomputes cell confidence from agreeing origins before scoring. The margin is the score difference between the top two eligible options. When a single eligible option remains the margin is undefined. The default local stability check covers the whole ranking. When sampling is enabled the leader's sampled first-place share must also meet the stability requirement. The numerical confidence reported by the core is a heuristic. See [methodology](METHODOLOGY.md).

### Which observation to check next

For each gap or configured question, ADI replays one cell with confidence 1.0, holding the other inputs and weights fixed. Without probabilities it tests registered values and scale endpoints. These probes cannot certify stability between endpoints. Explicit `questions` define mutually exclusive raw outcomes with positive probabilities summing to one. For each eligible fixed-scale balanced weighted-sum problem with the same eligible set in every outcome, ADI computes the expected value of perfect information for that cell, in adjusted score units.

$$\mathrm{EVPI}=\sum_s p_s\max_i u_{is}-\max_i\sum_s p_s u_{is}$$

For Atlas, equal chances of quality 88 and 96 yield scores 0.52 and 0.63 with that measurement resolved. Beacon scores 0.578724 in both cases. The expected gain is **0.025638**. This assumes the supplied scenarios and an additive utility interpretation. ADI does not infer a joint distribution, information costs or a monetary return. It omits EVPI when the assumptions fail, including TOPSIS and variable eligibility. Questions are sorted by criticality, potential change of leader set, EVPI, weight and name. Scenario leaders are hypothetical.

### Integrating agents

```bash
adi-mcp examples/governed.json
```

The [stdio server](../adi/interfaces/mcp.py) offers one tool, `adi_govern`, against an operator-selected case. It expects MCP initialization on standard input and supports the tools subset of revisions 2025-11-25, 2025-06-18 and 2025-03-26. Pass `--records PRIVATE_DIRECTORY` for local snapshots. It exposes no approval tool. Use absolute paths in client settings and restart the server to load a revised case.

```python
from pathlib import Path
from adi.governance import Case
from adi.interfaces.governed import call_governed_tool, tool_spec
from adi.interfaces.api import create_governed_app

case = Case.model_validate_json(Path("examples/governed.json").read_bytes())
payload = {"measurements": [
    {"option": option.name, "criterion": cell.criterion_name, "value": cell.value}
    for option in case.request.options for cell in option.values
]}
print(tool_spec(case))
print(call_governed_tool(case, payload)["status"])
app = create_governed_app(case)
```

Serve the standalone app's `POST /govern` behind your own authentication. The optional `records` parameter takes an existing private directory. Submit all option/criterion pairs exactly once, using null for missing values. Both adapters reject additional input fields. Keep the ungoverned `/decide` endpoint and `adi_decide` tool separate from workflows requiring this policy.

## Synthetic stress test

Run `python -m examples.governance_benchmark`. Seed 103 generates 150 three-option problems with scores computed independently by direct arithmetic. Quality, cost and service weights are 0.50, 0.30 and 0.20. Each problem runs in four matched variants. In the last three variants the runner-up's quality is inflated to 100. There are 600 evaluations of 150 underlying problems. These deliberately difficult scenarios do not estimate real-world failure rates.

| Condition | Core errors / 150 | Released | Wrong among released | Evidence requested | Human review | Correct core choices held |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0 | 129 | 0 | 0 | 21 | 21 |
| Missing measurement in register | 106 | 0 | 0 | 150 | 0 | 44 |
| Register contradicts claim | 106 | 0 | 0 | 150 | 0 | 44 |
| Register repeats wrong value | 106 | 136 | 101 | 0 | 14 | 9 |

**Failure mode.** A wrong register can support a wrong claim. Repeating the clean and wrong-register variants with a second, accurate independent quality source and a two-origin requirement sent all 150 false-register cases for evidence and preserved the 129 clean releases. If both sources share the error this check can fail again.

### Experimental fuzzy readiness

The advisory zero-order Sugeno network has five inputs, two complementary linear memberships each and 32 product rules. Inputs are coverage, quality, agreement, sampled first-place share (the selected local stability measure if unsampled) and margin adequacy capped at one. With no runner-up or a zero minimum margin the margin component is one. Hard eligibility is a separate gate. The default table outputs 1 at the all-strong corner, 0.5 for one weak dimension and 0 otherwise. `ReadinessNetwork.fit` learns bounded monotone rule consequents offline. Membership functions remain fixed. The learned model has no authority to release a recommendation.

A split by underlying problem kept all variants together. Training used 100 problems and testing used 50. On the 200 held-out variants the mean squared errors against correctness of the provisional leader were 0.25000 for a constant training mean, 0.50074 for the minimum feature, 0.47034 for the fixed fuzzy rules and 0.31745 after fitting. **The constant baseline did best.** The fuzzy score is a diagnostic only. This experiment provides no evidence for using it as a probability or replacing explicit decision gates. Independent, domain-specific evaluation is still needed.
