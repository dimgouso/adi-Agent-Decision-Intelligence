"""Small, tools-only MCP stdio server bound to a local, operator-supplied case."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from adi import __version__
from adi.governance import Case
from adi.interfaces.governed import Measurements, evaluate_measurements, tool_spec

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")


def serve(case: Case, incoming, outgoing, records: Path | None = None):
    """Serve one newline-delimited JSON-RPC session. Only the operator can choose files."""
    spec = tool_spec(case)
    state = "new"
    for line in incoming:
        request_id = None
        try:
            msg = json.loads(line)
            if (
                not isinstance(msg, dict)
                or msg.get("jsonrpc") != "2.0"
                or not isinstance(msg.get("method"), str)
            ):
                raise ValueError("Invalid request")
            method = msg["method"]
            if "id" not in msg:
                if method == "notifications/initialized" and state == "negotiated":
                    state = "ready"
                continue
            request_id = msg["id"]
            if type(request_id) not in (int, str):
                request_id = None
                raise ValueError("Invalid request ID")
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise TypeError("Invalid parameters")
            if method == "ping":
                result = {}
            elif method == "initialize" and state == "new":
                version = params.get("protocolVersion")
                if not isinstance(version, str):
                    raise TypeError("Missing protocol version")
                result = {
                    "protocolVersion": version if version in VERSIONS else VERSIONS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "adi-governance", "version": __version__},
                }
                state = "negotiated"
            elif state != "ready":
                raise ValueError("Expected initialization")
            elif method == "tools/list":
                result = {"tools": [spec]}
            elif method == "tools/call":
                if params.get("name") != spec["name"]:
                    raise ValueError("Unknown tool")
                try:
                    record = evaluate_measurements(
                        case, Measurements.model_validate(params.get("arguments"))
                    )
                    if records:
                        record.save(records / (record.digest + ".json"))
                    public = record.public_result()
                    result = {
                        "structuredContent": public,
                        "content": [{"type": "text", "text": json.dumps(public)}],
                    }
                except (ValidationError, ValueError, OSError) as exc:
                    message = (
                        "Invalid measurements"
                        if isinstance(exc, ValidationError)
                        else "Unable to preserve record"
                        if isinstance(exc, OSError)
                        else str(exc)
                    )
                    result = {"isError": True, "content": [{"type": "text", "text": message}]}
            else:
                raise LookupError("Unknown method")
            response = {"result": result}
        except json.JSONDecodeError:
            response = {"error": {"code": -32700, "message": "Parse error"}}
        except (TypeError, ValueError) as exc:
            response = {
                "error": {"code": -32600 if request_id is None else -32602, "message": str(exc)}
            }
        except LookupError as exc:
            response = {"error": {"code": -32601, "message": str(exc)}}
        print(
            json.dumps({"jsonrpc": "2.0", "id": request_id, **response}, allow_nan=False),
            file=outgoing,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--records", type=Path, help="Existing private audit directory")
    args = parser.parse_args()
    if args.records and not args.records.is_dir():
        parser.error("Choose an existing directory")
    serve(Case.model_validate_json(args.case.read_bytes()), sys.stdin, sys.stdout, args.records)


if __name__ == "__main__":
    main()
