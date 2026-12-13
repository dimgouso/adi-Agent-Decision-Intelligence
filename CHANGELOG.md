# Changelog

All notable changes to this project will be documented in this file.

The format is inspired by Keep a Changelog and the project uses Semantic Versioning.

## [2.0.0] - 2026-12-13

- Added [robust decisions](docs/ROBUST.md), fixed utility scales, finite minimax regret, measurement intervals, Bayesian updates, information values and an evidence-gated API.
- Changed risk and exploration modifiers to preserve dominance on complete equally supported inputs. Recheck custom margins and replay historic decisions using their generating version.
- Added an offline playground, a dominance audit, held-out aggregate routing comparisons and a [working manuscript](docs/PAPER.md).
- The historical [v1.0.1 archive](https://doi.org/10.5281/zenodo.18814451) retains its original DOI. The 2.0.0 source update makes no claim to a new archive or PyPI release.

### Feedback

- Initialize a new learning profile from the decision's effective weights before applying the first feedback adjustment. Explicitly disabled criteria retain zero weight.

### source independence

- Added optional [source lineage](docs/GOVERNANCE.md#source-independence) with transitive grouping, checks against the claim's own origin and per-cell diagnostics. Without a graph, distinct origin labels retain their previous meaning.
- Schema 3 receipts cover the lineage graph and independence results. Schema 1 and 2 receipts, replay and reviews remain supported.
- Added a runnable panel example and paired controls for shared inputs, incorrect provenance and simulated independent corroboration.

### winner stability

- Report local winner retention alongside whole-order stability. Include the criterion, direction and resulting leaders for each loss or tie.
- Add an optional winner-only review policy and independent checks of known column totals. The default continues to assess the full order.
- Schema 2 introduced winner stability and expected totals. See [policy selection and limitations](docs/GOVERNANCE.md#choosing-a-stability-scope).

### external evaluation

- Added [reproducible benchmarks](benchmarks/README.md) with two independent scoring libraries, published rankings, held-out ballots and controlled evidence faults. Benchmark dependencies are optional.

### optional governance

- Added an independent source register, conflict and coverage checks, abstention and named review events.
- Added versioned audit snapshots, SHA-256 receipts, deterministic replay and conditional information-value probes.
- Added governed Python, CLI, FastAPI and MCP interfaces, a synthetic stress test and an offline experimental Sugeno model. See [governance](docs/GOVERNANCE.md) for assumptions and observed failure modes.
- Core ranking remains available independently.

### decision robustness

- Added optional seeded weight sampling, example winning weights, fixed scales and fixed TOPSIS references. See the [methodology and exact example](docs/METHODOLOGY.md).
- **Migration required.** Check `status` before using `best_option`. Ties and infeasible requests now return null. Equal scores share ranks. Feedback requires a unique winner. Scenario rankings include eligible options only, and threshold estimates use full paths.
- Hard exclusions apply before normalization in every built-in policy, including exploratory. Set `constraint_priority_mode` explicitly to relax this. Penalize mode now applies a multiplier for hard violations.
- Local sensitivity and raw counterfactuals replay the selected scoring rules. Fuzzy scores respect their support, shoulder endpoints and cost direction.
- Duplicate identifiers, invalid scales, nonfinite observations, incomplete thresholds, unknown policy overrides and invalid weight profiles now fail validation.

### Earlier development changes (0.1.1)

### Added

- release automation for building distributions and publishing to TestPyPI or PyPI via GitHub Actions
- a dedicated publishing guide for PyPI Trusted Publishing setup
- CI package validation with `python -m build` and `twine check`

### Changed

- refined project metadata for distribution and package index presentation
- improved README positioning, installation guidance, and verification instructions
- cleaned repository ignores for generated build and cache artifacts

## [0.1.0] - 2026-02-28

### Added

- initial public release of the ADI decision engine
- weighted multi-criteria ranking with policy-based scoring
- explainability primitives including contributions, counterfactuals, and constraint reports
- scenario analysis and sensitivity reporting
- profile-based learning from user feedback
- CLI, FastAPI interface, and agent tool adapters for OpenAI and Anthropic
