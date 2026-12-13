"""Run python -m examples.source_independence from a checkout."""

from adi.governance import Case, Observation, SourceLineage, govern
from examples.winner_stability import panel_case


def syndicated_case() -> Case:
    """Two publishers sharing a tally sheet. All observations are synthetic."""
    case = panel_case()
    config = case.config
    config.policy.version = "two-confirmations-1"
    config.policy.stability_scope = "winner"
    config.policy.min_origins = 2
    config.lineage = SourceLineage(
        parents={
            "panel_a": [],
            "panel_b": [],
            "wire": ["panel_a", "panel_b"],
            "publisher": ["wire"],
            "observer": [],
        }
    )
    copies = [
        row.model_copy(update={"origin": "publisher", "source": "bulletin"})
        for row in config.observations
    ]
    config.observations.extend(copies)
    return case


def observer_sheet() -> list[Observation]:
    """Simulated separate tally, entered independently of the submitted case."""
    return [
        Observation(
            option=name,
            criterion=key,
            source="observer-sheet",
            origin="observer",
            revision="1",
            quality=1,
            value=score,
        )
        for name, a, b in [("Atlas", 60, 60), ("Beacon", 30, 10), ("Cedar", 10, 30)]
        for key, score in [("panel_a", a), ("panel_b", b)]
    ]


def main():
    case = syndicated_case()

    def show(label):
        record = govern(case.request, case.config)
        result = record.public_result()
        check = result["checks"][0]
        print(label, result["status"], result["best_option"] or "withheld")
        print(
            "  Atlas / panel_a",
            check["status"],
            "supporting groups",
            check["supporting_origins"],
            "of",
            check["required_origins"],
        )

    show("Two publishers")
    case.config.observations.extend(observer_sheet())
    show("With a separate tally")

    # The two publishers repeat the same attribution error. The observer disagrees.
    first, second = case.request.options[:2]
    first.values, second.values = second.values, first.values
    for row in case.config.observations:
        if row.origin != "observer" and row.option in ("Atlas", "Beacon"):
            row.option = "Atlas" if row.option == "Beacon" else "Beacon"
    show("Swapped identities")


if __name__ == "__main__":
    main()
