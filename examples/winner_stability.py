"""Run python -m examples.winner_stability from a checkout."""

from adi import DecisionRequest
from adi.governance import Case, GovernanceConfig, govern


def panel_case() -> Case:
    """Two panels each award 100 points. Their signed tally sheets are simulated."""
    request = DecisionRequest(
        criteria=[dict(name=k, weight=0.5) for k in ("panel_a", "panel_b")],
        options=[
            dict(
                name=name,
                values=[
                    dict(criterion_name="panel_a", value=a),
                    dict(criterion_name="panel_b", value=b),
                ],
            )
            for name, a, b in [("Atlas", 60, 60), ("Beacon", 30, 10), ("Cedar", 10, 30)]
        ],
    )
    config = GovernanceConfig(
        policy=dict(version="panels-1", expected_totals={"panel_a": 100, "panel_b": 100}),
        observations=[
            dict(
                option=name,
                criterion=panel,
                value=value,
                source=panel,
                revision="1",
                origin=panel,
                quality=1,
            )
            for panel, sheet in {
                "panel_a": {"Atlas": 60, "Beacon": 30, "Cedar": 10},
                "panel_b": {"Atlas": 60, "Beacon": 10, "Cedar": 30},
            }.items()
            for name, value in sheet.items()
        ],
    )
    return Case(request=request, config=config)


def main():
    case = panel_case()
    for scope in ("ranking", "winner"):
        case.config.policy.stability_scope = scope
        case.config.policy.version = f"panels-{scope}-1"
        result = govern(case.request, case.config).public_result()
        m = result["metrics"]
        print(
            f"{scope:8}  order {m['local_stability']:.0%}  winner {m['winner_stability']:.0%}"
            f"  {result['status']}  {result['best_option'] or 'withheld'}"
        )

    # A transcription error reaches both the input and its supporting sheet.
    case.request.options[0].values[0].value = 0
    case.config.observations[0].value = 0
    result = govern(case.request, case.config).public_result()
    print(result["status"], result["reasons"])


if __name__ == "__main__":
    main()
