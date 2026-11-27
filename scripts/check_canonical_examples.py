"""Run public examples in fresh processes with legacy API usage prohibited."""

import subprocess
import sys
from pathlib import Path

EXAMPLES = (
    ("examples.conditional", "--sampler", "tpe", "--budget", "2"),
    ("examples.automatic",),
    ("examples.typed_nested", "--budget", "2"),
    ("examples.decorated", "--budget", "2"),
    ("examples.document_review", "--budget", "2"),
    ("examples.occurrence_config", "--budget", "2"),
)

BOOTSTRAP = """
import runpy
import sys
import warnings
from dspy_structure import LegacyAPIWarning

warnings.simplefilter("error", LegacyAPIWarning)
sys.argv = sys.argv[1:]
runpy.run_module(sys.argv[0], run_name="__main__")
"""


def main() -> None:
    """Fail if an offline example enters a deprecated compatibility path.

    Set the filter after importing its category: Python startup -W handling may
    run before an editable installation's source path is available.
    """
    root = Path(__file__).resolve().parents[1]
    for arguments in EXAMPLES:
        result = subprocess.run(
            [sys.executable, "-c", BOOTSTRAP, *arguments],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode:
            raise SystemExit(f"Canonical example failed: {' '.join(arguments)}\n{result.stdout}\n{result.stderr}")
        print(f"Passed without legacy API usage: {arguments[0]}")


if __name__ == "__main__":
    main()
