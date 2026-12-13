"""Synthetic example only. Real approval belongs to an authenticated human operator."""

from pathlib import Path

from adi.governance import Case, Observation, govern, review


def main():
    case = Case.model_validate_json(Path(__file__).with_name("governed.json").read_bytes())
    original = govern(case.request, case.config)
    print("Missing report:", original.report.status, original.report.reasons)
    priority = original.report.priorities[0]
    print(f"Check {priority.option}/{priority.criterion} first. EVPI = {priority.evpi:.6f}")
    for probe in priority.probes:
        print(f"  If {probe.value:g}, provisional leaders: {probe.leaders}")
    case.config.observations.append(
        Observation(
            option="Atlas",
            criterion="quality",
            source="Lab-QA-47",
            revision="1",
            origin="IndependentLab",
            quality=0.9,
            value=96,
        )
    )
    pending = govern(case.request, case.config)
    print("Evidence complete:", pending.report.status, pending.report.reasons)
    print("First-place share:", f"{pending.report.metrics.first_place_share:.2%}")
    assert pending.report.status == "review_required" and pending.report.best_option is None
    reviewed = review(
        pending,
        reviewer="Simulated reviewer",
        action="approve",
        reason="Illustration only. The buyer confirmed the 55/45 preference.",
    )
    print("Simulated approval:", reviewed.public_result()["best_option"])
    print("Original reproduced:", reviewed.replay())


if __name__ == "__main__":
    main()
