"""Keep generated public API coverage and parameter descriptions in sync."""

import subprocess
import sys
from pathlib import Path


def test_documented_public_exports_and_parameters_match_runtime():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/check_docs.py"], cwd=root, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "public exports" in result.stdout
