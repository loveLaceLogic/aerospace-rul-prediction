"""Check that every citation in the answer key points to real evidence.

Usage:
    python -m scripts.check_fixture
"""

import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = BASE_DIR / "audit_fixture"


def load(filename):
    return json.loads((FIXTURE_DIR / filename).read_text())


def citation_is_valid(citation, before_commit):
    if "line" in citation:
        # Code citation: read that exact line from the old commit.
        result = subprocess.run(
            ["git", "show", f"{before_commit}:{citation['file']}"],
            cwd=BASE_DIR, capture_output=True, check=True,
        )
        lines = result.stdout.decode("utf-8").splitlines()
        return citation["contains"] in lines[citation["line"] - 1]

    # Data citation: follow the dotted key into the JSON file.
    value = json.loads((BASE_DIR / citation["file"]).read_text())
    for part in citation["key"].split("."):
        value = value[part]
    return value == citation["expected"]


def engine_overlap(filename):
    """Recount the overlap from the engine lists instead of trusting the summary."""
    splits = load(filename)["splits"]
    return len(set(splits["train"]["engine_ids"]) & set(splits["validation"]["engine_ids"]))


def main():
    key = load("expected_evidence.json")
    failures = 0

    for item in key["findings"] + [key["clean_control"]]:
        bad = [c for c in item["citations"] if not citation_is_valid(c, key["before_commit"])]
        failures += len(bad)
        total = len(item["citations"])
        print(f"{'FAIL' if bad else 'PASS'}  {item['id']} ({total - len(bad)}/{total} citations)")
        for c in bad:
            print(f"      wrong: {c}")

    for filename, expected in (("split_manifest.json", 0), ("split_manifest_leaking.json", 100)):
        found = engine_overlap(filename)
        failures += found != expected
        print(f"{'PASS' if found == expected else 'FAIL'}  {filename}: {found} engines overlap")

    if failures:
        raise SystemExit(f"\n{failures} check(s) failed")
    print("\nAll checks passed")


if __name__ == "__main__":
    main()