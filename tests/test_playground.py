"""Cross-check the self-contained browser example against the Python solver."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from adi.robust import Plan, analyze

ROOT = Path(__file__).parents[1]


@pytest.mark.skipif(not shutil.which("node"), reason="Optional browser logic check requires Node")
def test_playground_matches_engine():
    js = (ROOT / "docs/playground.html").read_text().split("<script>")[1].split("</script>")[0]
    runner = (
        js.split("let profiles=")[0]
        + """
const scenarios=JSON.parse(require('fs').readFileSync(0,'utf-8'));
console.log(JSON.stringify(scenarios.map(s=>solve(...s))));
"""
    )
    rng = random.Random(748)
    data = json.loads((ROOT / "examples/regret.json").read_bytes())
    example = [95, 50, 70, 80, 80, 80, 55, 98, 85]
    cases = [[example, 0, b, [0, 1, 2]] for b in [10, 18]]
    cases.extend(
        [
            [
                rng.choices(range(101), k=9),
                rng.choice([0, 0, 1, 10, 25]),
                rng.randrange(101),
                rng.choice([[0], [1, 2], [0, 1, 2], [0, 1, 2]]),
            ]
            for _ in range(500)
        ]
    )
    cases.append([[None] * 9, 0, 0, [0, 1, 2]])
    outputs = json.loads(
        subprocess.check_output(["node", "-e", runner], input=json.dumps(cases).encode())
    )
    keys = list(data["curves"])
    for (x, d, b, profiles), out in zip(cases, outputs, strict=True):
        values = data["worlds"]["baseline"]["values"]
        for i, row in enumerate(values.values()):
            for j, k in enumerate(keys):
                v = x[i * 3 + j]
                row[k] = [max(0, v - d), min(100, v + d)] if d else v
        ps = {keys[p]: data["profiles"][keys[p]] for p in profiles}
        mass = sum(p["probability"] for p in ps.values())
        ps = {k: {**p, "probability": p["probability"] / mass} for k, p in ps.items()}
        result = analyze(Plan.model_validate({**data, "profiles": ps, "regret_budget": b / 100}))
        assert out["action"] == result.action
        if result.regret:
            assert out["regret"] == pytest.approx([100 * v for v in result.regret.values()])
        if result.action == "DECIDE":
            assert out["title"] == result.best_option
        if result.action == "ASK":
            assert keys[out["query"]] == result.query.criterion
