"""Rebuild a local, SHA-256-checked cache without vendoring data or dependencies."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".inputs"
MANIFEST = json.loads((HERE / "sources.json").read_text())


def verify(*, fetch=False):
    for item in MANIFEST:
        relative = f"{item['repo']}/{item['path']}"
        target = CACHE / relative
        if not target.is_file() and not fetch:
            raise FileNotFoundError(f"{relative} missing. Run python -m benchmarks.sources")
        if target.is_file():
            content = target.read_bytes()
        else:
            url = (
                f"https://raw.githubusercontent.com/{item['repo']}/{item['commit']}/{item['path']}"
            )
            with urlopen(url, timeout=45) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(f"Digest mismatch for {relative}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


if __name__ == "__main__":
    verify(fetch=True)
    print(f"Verified {len(MANIFEST)} inputs")
