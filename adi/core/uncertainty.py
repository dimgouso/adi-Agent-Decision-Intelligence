"""ADI Uncertainty module — confidence propagation and robustness analysis.

Computes per-option confidence scores based on:
- Evidence quality for each criterion value
- Missing value penalties (proportional to criterion weight)
- Robustness: how stable the ranking is under weight perturbations
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from adi.core.policy import Policy
from adi.schemas.decision_output import SensitivityReport, WeightRobustness, WinnerChange
from adi.schemas.decision_request import Criterion, Option, WeightSampling


def compute_evidence_quality(
    option: Option,
    criterion: Criterion,
) -> float:
    """
    Average evidence quality for an option-criterion pair.
    If option has explicit confidence for this criterion, use it; else derive from evidence.
    Returns 0.5 (neutral) if no evidence and no explicit confidence.
    """
    explicit = option.get_confidence(criterion.name)
    if explicit is not None:
        return float(explicit)
    evidence = option.get_evidence(criterion.name)
    if not evidence:
        return 0.5
    return float(np.mean([e.quality for e in evidence]))


def compute_option_confidence(
    option: Option,
    criteria: list[Criterion],
    normalized_weights: np.ndarray,
    policy: Policy,
) -> float:
    """
    Compute confidence score [0, 1] for a single option.

    Confidence reduces when:
    - Criterion values are missing (missingness_penalty_factor)
    - Evidence quality is low (uncertainty_penalty_factor)

    Base confidence = 1.0, reduced by penalties.
    """
    confidence = 1.0

    for i, criterion in enumerate(criteria):
        weight = float(normalized_weights[i])
        raw_value = option.get_value(criterion.name)

        if raw_value is None:
            # Missing value: penalty proportional to criterion weight
            confidence -= policy.missingness_penalty_factor * weight
        else:
            # Low evidence quality: penalty proportional to uncertainty factor
            eq = compute_evidence_quality(option, criterion)
            quality_deficit = 1.0 - eq  # how much quality is missing
            confidence -= policy.uncertainty_penalty_factor * quality_deficit * weight

    return max(0.0, min(1.0, confidence))


def compute_all_confidences(
    options: list[Option],
    criteria: list[Criterion],
    normalized_weights: np.ndarray,
    policy: Policy,
) -> np.ndarray:
    """
    Compute confidence scores for all options.
    Returns (n_options,) array of confidence values.
    """
    return np.array(
        [
            compute_option_confidence(option, criteria, normalized_weights, policy)
            for option in options
        ]
    )


def apply_confidence_adjustment(
    scores: np.ndarray,
    confidences: np.ndarray,
    uncertainty_penalty_factor: float,
) -> np.ndarray:
    """
    Adjust final scores by confidence. Low-confidence options score lower.
    adjusted = score * (1 - penalty_factor * (1 - confidence))
    """
    penalties = 1.0 - uncertainty_penalty_factor * (1.0 - confidences)
    return scores * np.clip(penalties, 0.0, 1.0)


ScoreFunction = Callable[[np.ndarray], np.ndarray]


def rank_keys(scores: np.ndarray) -> np.ndarray:
    """Ignore insignificant float noise consistently across ranking and replay."""
    return np.round(scores, decimals=12)


def robustness_check(
    matrix: np.ndarray,
    weights: np.ndarray,
    option_names: list[str],
    perturbation_pct: float = 10.0,
    *,
    score_fn: ScoreFunction | None = None,
) -> tuple[float, list[tuple[str, str]], dict[str, float]]:
    """Count changes in the weak order separately for each direction of each weight."""
    from adi.core.mcda import weighted_sum_score

    criteria = [str(i) for i in range(len(weights))]
    if len(option_names) < 2:
        # Preserve the tuple API's per-weight zeroes for an empty set of pairs.
        return 1.0, [], dict.fromkeys(criteria, 0.0)
    report = local_sensitivity(
        weights,
        criteria,
        option_names,
        perturbation_pct,
        score_fn or (lambda w: weighted_sum_score(matrix, w)),
    )
    return report.overall_stability, report.unstable_pairs, report.weight_sensitivity


def local_sensitivity(
    weights: np.ndarray,
    criteria: list[str],
    option_names: list[str],
    perturbation_pct: float,
    score: ScoreFunction,
) -> SensitivityReport:
    """Test the whole order and unique winner in the same scoring passes."""
    if len(option_names) < 2:
        return SensitivityReport(
            overall_stability=float(len(option_names)),
            winner_stability=1.0 if option_names else None,
        )
    baseline = rank_keys(score(weights))
    first = np.flatnonzero(baseline == baseline.max())
    winner = first[0] if len(first) == 1 else None
    winner_changes = []
    checks = 0
    left, right = np.triu_indices(len(option_names), 1)
    original = np.sign(baseline[left] - baseline[right])
    unstable = np.zeros_like(original, dtype=bool)
    sensitivity = {}
    for i in range(len(weights)):
        changed = 0
        for sign in (1, -1):
            perturbed = weights.astype(float, copy=True)
            perturbed[i] *= 1 + sign * perturbation_pct / 100
            scores = rank_keys(score(perturbed / perturbed.sum()))
            flips = np.sign(scores[left] - scores[right]) != original
            unstable |= flips
            changed += int(flips.any())
            # A zero-weight criterion cannot be activated by a relative perturbation.
            if winner is not None and weights[i] > 0:
                checks += 1
                leaders = np.flatnonzero(scores == scores.max())
                if len(leaders) != 1 or leaders[0] != winner:
                    winner_changes.append(
                        WinnerChange(
                            criterion_name=criteria[i],
                            direction="increase" if sign > 0 else "decrease",
                            leaders=[option_names[j] for j in leaders],
                        )
                    )
        sensitivity[criteria[i]] = changed / 2
    pairs = [(option_names[a], option_names[b]) for a, b in zip(left[unstable], right[unstable])]
    return SensitivityReport(
        overall_stability=1 - sum(sensitivity.values()) / len(weights),
        unstable_pairs=pairs,
        weight_sensitivity=sensitivity,
        winner_checks=checks,
        winner_changes=winner_changes,
        winner_stability=(checks - len(winner_changes)) / checks if checks else None,
    )


def sample_weights(
    settings: WeightSampling,
    weights: np.ndarray,
    criteria: list[str],
    names: list[str],
    score: ScoreFunction,
) -> WeightRobustness:
    """Estimate first-place shares and mean ranks, splitting ties symmetrically."""
    rng = np.random.default_rng(settings.seed)
    positive = weights > 0
    alpha = weights[positive] * settings.concentration
    draw = np.zeros_like(weights)
    first = np.zeros(len(names))
    ranks = np.zeros(len(names))
    ties = 0
    examples = {}
    for _ in range(settings.samples):
        draw[positive] = rng.dirichlet(alpha)
        scores = rank_keys(score(draw))
        # Equal scores occupy a block of ranks. Each gets the block's mean rank.
        _, group, counts = np.unique(-scores, return_inverse=True, return_counts=True)
        ranks += (np.cumsum(counts) - (counts - 1) / 2)[group]
        first += (group == 0) / counts[0]
        if counts[0] > 1:
            ties += 1
        else:
            winner = names[int(np.argmax(scores))]
            if winner not in examples:
                examples[winner] = dict(zip(criteria, draw.tolist()))
    return WeightRobustness(
        samples=settings.samples,
        seed=settings.seed,
        concentration=settings.concentration,
        first_place_share=dict(zip(names, first / settings.samples)),
        mean_rank=dict(zip(names, ranks / settings.samples)),
        tied_first_share=ties / settings.samples,
        example_winning_weights=examples,
    )
