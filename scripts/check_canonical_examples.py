"""Execute the progressive offline API lessons in fresh processes."""

import subprocess
import sys
from pathlib import Path

EXAMPLES = (
    ("examples.basic", "--budget", "2"),
    ("examples.construction",),
    ("examples.nested", "--sampler", "tpe", "--budget", "2"),
    ("examples.dependencies",),
    ("examples.semantic",),
    ("examples.decision_middleware",),
    ("examples.decision_ensemble",),
)


def main() -> None:
    """Fail if any canonical lesson cannot run with the replacement API."""
    root = Path(__file__).resolve().parents[1]
    for arguments in EXAMPLES:
        result = subprocess.run(
            [sys.executable, "-B", "-m", *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode:
            raise SystemExit(f"Canonical example failed: {' '.join(arguments)}\n{result.stdout}\n{result.stderr}")
        print(f"Passed offline lesson: {arguments[0]}")


if __name__ == "__main__":
    main()
