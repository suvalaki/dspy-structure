"""Public example CLIs remain runnable without deprecated contract routes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module,arguments",
    [
        ("examples.automatic", []),
        ("examples.conditional", ["--budget", "2", "--sampler", "semantic-mock"]),
        ("examples.typed_nested", ["--budget", "2"]),
        ("examples.decorated", ["--budget", "2"]),
        ("examples.document_review", ["--budget", "2"]),
        ("examples.occurrence_config", ["--budget", "2"]),
    ],
)
def test_canonical_example_cli_treats_legacy_api_warnings_as_errors(module, arguments):
    script = """
import runpy
import sys
import warnings
from dspy_structure.errors import LegacyAPIWarning

warnings.simplefilter("error", LegacyAPIWarning)
module = sys.argv[1]
sys.argv = [module, *sys.argv[2:]]
runpy.run_module(module, run_name="__main__")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, module, *arguments],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    assert isinstance(result, dict)
    optimization = result.get("optimization", result)
    assert optimization.get("best_score", optimization.get("score")) > 0
    assert "LegacyAPIWarning" not in completed.stderr
    assert "Invalid -W option ignored" not in completed.stderr
