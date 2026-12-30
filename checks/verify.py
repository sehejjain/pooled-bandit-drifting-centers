"""Run the count calculations offline and compare their standard output."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
TASKS = (
    "replay", "counts", "policies", "scales", "boundary", "identities",
    "adaptation", "tradeoff", "finite", "drift", "sharp", "twopairs",
    "allbudgets", "twogaps", "sizes", "rare", "polynomial",
)


def main():
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or later")
    lines = (HERE / "EXPECTED.sha256").read_text(encoding="ascii").splitlines()
    expected = {name: digest for digest, name in (line.split() for line in lines)}
    if len(lines) != len(TASKS) or set(expected) != {f"{name}.json" for name in TASKS}:
        raise ValueError("Expected exactly one digest per calculation")
    for name in TASKS:
        # The replay uses assertions. Isolated child interpreters ignore PYTHONOPTIMIZE.
        data = subprocess.check_output(
            [sys.executable, "-I", "-B", str(HERE / f"{name}.py")], timeout=180
        )
        json.loads(data)
        digest = sha256(data).hexdigest()
        if digest != expected[f"{name}.json"]:
            raise ValueError(f"Unexpected output from {name}.py ({digest})")
        if name == "polynomial":
            reference = HERE.parent / "expected/polynomial.json"
            if reference.read_bytes() != data:
                raise ValueError("The coefficient file differs from the certified output")
        print("PASS", name, digest, flush=True)
    print(f"All {len(TASKS)} calculations match.")


if __name__ == "__main__":
    main()
