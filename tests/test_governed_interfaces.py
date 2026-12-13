"""Integration checks with a real MCP subprocess, FastAPI test app and CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from adi.governance import Case, DecisionRecord, Observation
from adi.interfaces.api import create_governed_app
from adi.interfaces.cli import app
from adi.interfaces.governed import call_governed_tool, tool_spec

FILE = Path(__file__).parents[1] / "examples" / "governed.json"


@pytest.fixture
def case():
    case = Case.model_validate_json(FILE.read_bytes())
    case.request.weight_sampling = None
    return case


@pytest.fixture
def payload(case):
    return {
        "measurements": [
            dict(option=o.name, criterion=v.criterion_name, value=v.value)
            for o in case.request.options
            for v in o.values
        ]
    }


def test_review_and_replay_cli(tmp_path, case):
    case.config.policy.require_review = True
    case.config.observations.append(
        Observation(
            option="Atlas",
            criterion="quality",
            source="cert",
            revision="1",
            quality=0.9,
            origin="lab",
            value=96,
        )
    )
    path = tmp_path / "case.json"
    path.write_text(case.model_dump_json())
    runner = CliRunner()
    pending = tmp_path / "pending.json"
    revised = tmp_path / "revised.json"
    result = runner.invoke(app, ["govern", str(path), "--record", str(pending)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "review_required"
    result = runner.invoke(
        app,
        [
            "review",
            str(pending),
            "--reviewer",
            "Tester",
            "--action",
            "approve",
            "--reason",
            "Synthetic test",
            "--output",
            str(revised),
        ],
    )
    assert result.exit_code == 0, result.output
    response = json.loads(result.output)
    assert response["best_option"] == "Atlas" and response["status"] == "approved"
    assert (
        runner.invoke(app, ["replay", str(revised), "--digest", response["digest"]]).exit_code == 0
    )
    assert runner.invoke(app, ["replay", str(revised), "--digest", "wrong"]).exit_code != 0


def test_separate_api_matches_agent_and_persists(tmp_path, case, payload):
    tool = call_governed_tool(case, payload)
    assert tool["status"] == "request_evidence"
    with TestClient(create_governed_app(case, records=tmp_path)) as client:
        response = client.post("/govern", json=payload)
        assert response.status_code == 200
        data = response.json()
        record = DecisionRecord.model_validate_json(
            (tmp_path / (data.pop("digest") + ".json")).read_bytes()
        )
        assert record.replay()
        tool.pop("digest")
        assert data == tool
        for path in ["/decide", "/review"]:
            assert client.post(path, json=payload).status_code == 404
        assert client.post("/govern", json=payload | {"config": {}}).status_code == 422


@pytest.mark.parametrize(
    "bad", ["policy", "confidence", "unknown", "duplicate", "missing", "invalid"]
)
def test_agent_cannot_edit_case_or_change_source_confidence(case, payload, bad):
    rows = payload["measurements"]
    if bad == "policy":
        payload["policy"] = {"min_coverage": 0}
    if bad == "confidence":
        rows[0]["confidence"] = 1
    if bad == "unknown":
        rows[0]["criterion"] = "not-a-criterion"
    if bad == "duplicate":
        rows.append(rows[0])
    if bad == "missing":
        rows.pop()
    if bad == "invalid":
        rows[0]["value"] = float("nan")
    with pytest.raises((ValueError, ValidationError)):
        call_governed_tool(case, payload)


def test_stdio_mcp(tmp_path, case, payload):
    conf = tmp_path / "fixture.json"
    conf.write_text(case.model_dump_json())
    messages = [
        dict(
            id=1,
            method="initialize",
            params={
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "tester", "version": "1"},
            },
        ),
        dict(method="notifications/initialized"),
        dict(id=2, method="tools/list"),
        dict(id=3, method="tools/call", params={"name": "adi_govern", "arguments": payload}),
        dict(
            id=4,
            method="tools/call",
            params={"name": "adi_govern", "arguments": {"measurements": []}},
        ),
        dict(id=5, method="tools/call", params={"name": "approve", "arguments": {}}),
        dict(id=6, method="ping"),
    ]
    lines = "".join(json.dumps({"jsonrpc": "2.0", **msg}) + "\n" for msg in messages)
    result = subprocess.run(
        [sys.executable, "-m", "adi.interfaces.mcp", str(conf), "--records", str(tmp_path)],
        input=lines,
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    out = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["id"] for r in out] == [1, 2, 3, 4, 5, 6]
    assert out[0]["result"]["capabilities"] == {"tools": {}}
    assert out[1]["result"]["tools"] == [tool_spec(case)]
    data = out[2]["result"]["structuredContent"]
    assert data["best_option"] is None and data["status"] == "request_evidence"
    assert (tmp_path / (data["digest"] + ".json")).exists()
    assert out[3]["result"]["isError"]
    assert out[4]["error"]["code"] == -32602
    assert out[5]["result"] == {}


def test_api_respects_host_winner_scope_and_totals():
    from examples.winner_stability import panel_case

    case = panel_case()
    case.config.policy.stability_scope = "winner"
    measurements = [
        dict(option=o.name, criterion=v.criterion_name, value=v.value)
        for o in case.request.options
        for v in o.values
    ]
    with TestClient(create_governed_app(case)) as client:
        payload = {"measurements": measurements}
        result = client.post("/govern", json=payload).json()
        assert result["best_option"] == "Atlas"
        assert result["metrics"]["winner_stability"] == 1
        assert result["metrics"]["local_stability"] == 0
        assert result["metrics"]["stability_scope"] == "winner"
        assert "winner_changes" not in result["metrics"]
        assert client.post("/govern", json=payload | {"expected_totals": {}}).status_code == 422
        measurements[0]["value"] = 0
        blocked = client.post("/govern", json=payload).json()
        assert blocked["best_option"] is None
        assert "panel_a: total differs from policy" in blocked["reasons"]
