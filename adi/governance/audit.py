"""Portable decision snapshots. Keep the receipt separately from the sensitive record."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from adi import __version__
from adi.governance.engine import evaluate
from adi.governance.models import Case, Contract, GovernanceConfig, GovernanceReport, Label
from adi.schemas.decision_output import DecisionOutput
from adi.schemas.decision_request import DecisionRequest


def _digest(obj: dict) -> str:
    payload = json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class Review(Contract):
    reviewer: Label
    reason: Label
    action: Literal["approve", "reject"]
    reviewed_at: datetime
    parent_digest: str


# Preserve old receipts exactly. verify() rejects non-default fields outside each schema.
_V2_EXCLUDE = {
    "case": {"config": {"lineage": True}},
    "report": {"checks": {"__all__": {"independence"}}},
}
_V1_EXCLUDE = {
    "case": {"config": {"lineage": True, "policy": {"stability_scope", "expected_totals"}}},
    "ranking": {"sensitivity": {"winner_stability", "winner_checks", "winner_changes"}},
    "report": {**_V2_EXCLUDE["report"], "metrics": {"winner_stability", "stability_scope"}},
}
_EXCLUDE = {1: _V1_EXCLUDE, 2: _V2_EXCLUDE, 3: {}}


class DecisionRecord(Contract):
    schema_version: Literal[1, 2, 3] = 3
    engine_version: str
    numpy_version: str
    created_at: datetime
    case: Case
    ranking: DecisionOutput
    report: GovernanceReport
    review: Review | None = None
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")

    def _hash(self) -> str:
        exclude = _EXCLUDE[self.schema_version]
        return _digest(self.model_dump(mode="json", exclude={**exclude, "digest": True}))

    def verify(self, expected_digest: str | None = None) -> bool:
        if self.schema_version not in _EXCLUDE:
            return False
        if self.schema_version < 3 and (
            self.case.config.lineage is not None
            or any(c.independence is not None for c in self.report.checks)
        ):
            return False
        if self.schema_version == 1:
            s = self.ranking.sensitivity
            m = self.report.metrics
            if (
                self.case.config.policy.stability_scope != "ranking"
                or self.case.config.policy.expected_totals != {}
                or m.stability_scope != "ranking"
                or m.winner_stability is not None
                or s.winner_stability is not None
                or s.winner_checks != 0
                or s.winner_changes != []
            ):
                return False
        if self.digest != self._hash() or (
            expected_digest is not None and expected_digest != self.digest
        ):
            return False
        if self.review:
            parent = self.model_copy(update={"review": None})
            return (
                self.report.status == "review_required"
                and self.review.parent_digest == parent._hash()
            )
        return True

    def save(self, path: Path) -> None:
        """Create an owner-only record and never replace an earlier event."""
        if not self.verify():
            raise ValueError("Invalid decision record")
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8"
        ) as file:
            exclude = _EXCLUDE[self.schema_version]
            file.write(self.model_dump_json(indent=2, exclude=exclude))

    def replay(self) -> bool:
        """Recompute the original machine assessment. Never infer a human approval."""
        if not self.verify():
            return False
        ranking, report = evaluate(self.case, self.ranking.policy_parameters)
        if self.schema_version == 1:
            # Only the original fields were recorded. Compare them after full recomputation.
            ranking.sensitivity.winner_stability = None
            ranking.sensitivity.winner_checks = 0
            ranking.sensitivity.winner_changes = []
            report.metrics.winner_stability = None
        return ranking == self.ranking and report == self.report

    def public_result(self) -> dict:
        """Omit the provisional ranking and evidence documents from agent responses."""
        if not self.verify():
            raise ValueError("Invalid decision record")
        exclude = _EXCLUDE[self.schema_version].get("report")
        summary = self.report.model_dump(mode="json", exclude=exclude)
        if self.review:
            if self.review.action == "approve":
                summary.update(status="approved", best_option=self.ranking.best_option)
            else:
                summary.update(status="rejected", best_option=None)
        return dict(summary, digest=self.digest)


def govern(request: DecisionRequest, config: GovernanceConfig) -> DecisionRecord:
    """Snapshot the validated request, source register, policy and assessment without writing files."""
    case = Case.model_validate_json(Case(request=request, config=config).model_dump_json())
    ranking, report = evaluate(case)
    record = DecisionRecord(
        engine_version=__version__,
        numpy_version=np.__version__,
        created_at=datetime.now(timezone.utc),
        case=case,
        ranking=ranking,
        report=report,
        digest="0" * 64,
    )
    record.digest = record._hash()
    return record


def review(
    record: DecisionRecord, *, reviewer: str, reason: str, action: Literal["approve", "reject"]
) -> DecisionRecord:
    """Record a host-authenticated review separately. Evidence gaps cannot be overridden."""
    if record.review or record.report.status != "review_required" or not record.replay():
        raise ValueError("Only a reproducible pending review can be approved or rejected")
    event = Review(
        reviewer=reviewer,
        reason=reason,
        action=action,
        reviewed_at=datetime.now(timezone.utc),
        parent_digest=record.digest,
    )
    revised = record.model_copy(deep=True)
    revised.review = event
    revised.digest = revised._hash()
    return revised
