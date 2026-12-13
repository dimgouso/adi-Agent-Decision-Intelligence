"""Reproducible, synthetic stress test. Run python -m examples.governance_benchmark."""

from __future__ import annotations

from collections import Counter

import numpy as np

from adi import DecisionRequest, decide
from adi.governance import GovernanceConfig, ReadinessNetwork, govern

MODES = ("clean", "missing", "conflict", "wrong_register")
NAMES = ("A", "B", "C")
KEYS = ("quality", "cost", "service")
WEIGHTS = (0.50, 0.30, 0.20)


def experiment(n=150, seed=103):
    """Compare on paired cases. The oracle uses the latent matrix and direct arithmetic."""
    rng = np.random.default_rng(seed)
    results = []
    cross_check = Counter()
    for _ in range(n):
        actual = rng.uniform(0, 100, (3, 3))
        utilities = actual / 100
        utilities[:, 1] = 1 - utilities[:, 1]
        scores = np.sum(utilities * WEIGHTS, axis=1)
        winner = NAMES[int(scores.argmax())]
        # Inflate a challenger's score. The fixed rule makes these adversarial cases.
        challenger = int(np.argsort(scores)[-2])
        for mode in MODES:
            shown = actual.copy()
            if mode != "clean":
                shown[challenger, 0] = 100
            observations = []
            for i, name in enumerate(NAMES):
                for j, key in enumerate(KEYS):
                    if i == challenger and j == 0 and mode == "missing":
                        continue
                    observations.append(
                        dict(
                            option=name,
                            criterion=key,
                            source=f"{name}-{key}",
                            origin="lab",
                            revision="1",
                            quality=1,
                            value=float(shown[i, j] if mode == "wrong_register" else actual[i, j]),
                        )
                    )
            request = DecisionRequest(
                criteria=[
                    dict(
                        name=k,
                        weight=w,
                        bounds=[0, 100],
                        direction="cost" if k == "cost" else "benefit",
                    )
                    for k, w in zip(KEYS, WEIGHTS)
                ],
                options=[
                    dict(
                        name=name,
                        values=[
                            dict(criterion_name=k, value=float(v), confidence=1)
                            for k, v in zip(KEYS, row)
                        ],
                    )
                    for name, row in zip(NAMES, shown)
                ],
            )
            core = decide(request)
            record = govern(
                request,
                GovernanceConfig(policy={"version": "benchmark-1"}, observations=observations),
            )
            if mode in ("wrong_register", "clean"):
                # Repeat with independent quality observations. Other cells remain unchanged.
                corroborated = observations + [
                    dict(
                        option=name,
                        criterion="quality",
                        source=f"independent-{name}",
                        origin="lab-2",
                        revision="1",
                        quality=1,
                        value=float(actual[i, 0]),
                    )
                    for i, name in enumerate(NAMES)
                ]
                strict = govern(
                    request,
                    GovernanceConfig(
                        policy={"version": "benchmark-2", "required_origins": {"quality": 2}},
                        observations=corroborated,
                    ),
                )
                cross_check[(mode, strict.report.status)] += 1
            report = record.report
            metrics = report.metrics
            features = [
                metrics.coverage,
                metrics.evidence_quality,
                metrics.agreement,
                metrics.local_stability,
                min(1, metrics.margin / 0.02),
            ]
            results.append(
                (
                    mode,
                    core.best_option == winner,
                    report.status,
                    report.best_option == winner,
                    features,
                    record.ranking.best_option == winner,
                )
            )
    return results, cross_check


def main():
    rows, cross_check = experiment()
    print(
        "mode            n   core_wrong   released  released_wrong   evidence   review   correct_core_held"
    )
    for mode in MODES:
        group = [r for r in rows if r[0] == mode]
        status = Counter(r[2] for r in group)
        print(
            f"{mode:14} {len(group):3d} {sum(not r[1] for r in group):12} {status['recommended']:10}"
            f" {sum(r[2] == 'recommended' and not r[3] for r in group):15}"
            f" {status['request_evidence']:10} {status['review_required']:8}"
            f" {sum(r[1] and r[2] != 'recommended' for r in group):19}"
        )
    print("Independent second quality source:", dict(cross_check))
    # Separate groups of four paired variants before training. No threshold tuning on test cases.
    split = 100 * len(MODES)
    features = np.array([r[4] for r in rows])
    labels = np.array([r[5] for r in rows], dtype=float)
    test = features[split:]
    scores = {
        "constant training mean": np.full(len(test), labels[:split].mean()),
        "simple minimum": test.min(axis=1),
        "fixed Sugeno": ReadinessNetwork().predict(test),
        "fitted Sugeno": ReadinessNetwork().fit(features[:split], labels[:split]).predict(test),
    }
    print("Held-out mean squared error vs. correctness of the provisional leader")
    for name, pred in scores.items():
        print(f"{name}: {np.mean((pred - labels[split:]) ** 2):.5f}")


if __name__ == "__main__":
    main()
