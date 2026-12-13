"""Run from the checkout with python -m examples.robustness."""

from pathlib import Path

from adi import DecisionRequest, WeightProfile, decide


def main():
    request = DecisionRequest.model_validate_json(
        Path(__file__).with_name("supplier.json").read_text()
    )
    out = decide(request)
    print(f"Base decision: {out.status}, leaders: {out.leaders}")
    print(f"Local stability: {out.sensitivity.overall_stability:.1%}")
    for row in out.ranking:
        print(row.option_name, row.elimination_reason if row.eliminated else f"{row.score:.4f}")
    report = out.weight_robustness
    if report is None:
        return
    print(f"First-place shares over {report.samples:,} weight draws")
    for name, share in report.first_place_share.items():
        print(f"{name}: {share:.2%} (mean rank {report.mean_rank[name]:.3f})")
    for name, weights in report.example_winning_weights.items():
        changed = request.model_copy(
            update={"preferences": WeightProfile(weights=weights), "weight_sampling": None}
        )
        replay = decide(changed)
        assert replay.best_option == name
        print(f"Replayed {name}: " + ", ".join(f"{key}={w:.4f}" for key, w in weights.items()))


if __name__ == "__main__":
    main()
