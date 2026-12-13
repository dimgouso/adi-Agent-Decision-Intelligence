"""ADI Typer CLI — command-line interface for the decision engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="adi",
    help="Agent Decision Intelligence — structured decision making with explainability.",
    add_completion=False,
)


@app.command()
def decide(
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Path to JSON file containing a DecisionRequest."),
    ] = None,
    policy: Annotated[
        str | None,
        typer.Option(
            "--policy", "-p", help="Override policy name (balanced / risk_averse / exploratory)."
        ),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Write DecisionOutput JSON to this file (default: stdout)."
        ),
    ] = None,
    pretty: Annotated[bool, typer.Option(help="Pretty-print JSON output.")] = True,
) -> None:
    """Run the ADI decision pipeline on a DecisionRequest JSON file."""
    from adi.core.decision_engine import decide as _decide
    from adi.schemas.decision_request import DecisionRequest

    if input_file is None:
        if not sys.stdin.isatty():
            raw = sys.stdin.read()
        else:
            typer.echo("Error: provide --input or pipe JSON to stdin.", err=True)
            raise typer.Exit(1)
    else:
        raw = input_file.read_text()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        typer.echo(f"Error: invalid JSON — {e}", err=True)
        raise typer.Exit(1)

    if policy:
        data["policy_name"] = policy

    try:
        request = DecisionRequest.model_validate(data)
    except ValueError as e:
        typer.echo(f"Error: invalid DecisionRequest — {e}", err=True)
        raise typer.Exit(1)

    result = _decide(request)

    indent = 2 if pretty else None
    output_json = result.model_dump_json(indent=indent)

    if output_file:
        output_file.write_text(output_json)
        typer.echo(f"Decision written to {output_file}")
    else:
        typer.echo(output_json)


@app.command()
def policies() -> None:
    """List all available policies."""
    from adi.core.policy import get_default_registry

    registry = get_default_registry()
    available = registry.list_available()
    typer.echo("Available policies:")
    for name in available:
        policy = registry.get(name)
        typer.echo(f"  {name:20s}  strategy={policy.strategy.value}")


@app.command()
def validate(
    input_file: Annotated[Path, typer.Argument(help="Path to DecisionRequest JSON file.")],
) -> None:
    """Validate a DecisionRequest JSON file without running the engine."""
    from adi.schemas.decision_request import DecisionRequest

    try:
        data = json.loads(input_file.read_text())
        DecisionRequest.model_validate(data)
        typer.echo(f"✓ Valid DecisionRequest in {input_file}")
    except (ValueError, OSError) as e:
        typer.echo(f"✗ Validation failed: {e}", err=True)
        raise typer.Exit(1)


def _print_record(record, destination: Path | None):
    if destination:
        record.save(destination)
    typer.echo(json.dumps(record.public_result(), indent=2, ensure_ascii=False))


@app.command("govern")
def govern_case(case_file: Path, record: Annotated[Path | None, typer.Option("--record")] = None):
    """Assess a trusted case. Optionally keep the sensitive snapshot for local review."""
    from adi.governance import Case, govern

    try:
        case = Case.model_validate_json(case_file.read_text(encoding="utf-8"))
        _print_record(govern(case.request, case.config), record)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def replay(record: Path, digest: Annotated[str | None, typer.Option("--digest")] = None):
    """Check a record against an optional separate receipt, then recompute its result."""
    from adi.governance import DecisionRecord

    try:
        original = DecisionRecord.model_validate_json(record.read_text(encoding="utf-8"))
        if not original.verify(digest) or not original.replay():
            raise ValueError("Record verification or replay failed")
        typer.echo("Verified and reproduced " + original.digest)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("review")
def review_case(
    record: Path,
    reviewer: Annotated[str, typer.Option()],
    reason: Annotated[str, typer.Option()],
    action: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
):
    """Record a named approve/reject action in a new file."""
    from adi.governance import DecisionRecord, review

    try:
        original = DecisionRecord.model_validate_json(record.read_text(encoding="utf-8"))
        revised = review(original, reviewer=reviewer, reason=reason, action=action)
        _print_record(revised, output)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("robust")
def robust_case(plan_file: Path):
    """Analyze a trusted, fixed-scale plan locally. Includes provisional scores."""
    from adi.robust import Plan, analyze

    try:
        plan = Plan.model_validate_json(plan_file.read_bytes())
        typer.echo(analyze(plan).model_dump_json(indent=2))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc


if __name__ == "__main__":
    app()
