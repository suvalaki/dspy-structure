"""Public exports and the registry-only import boundary."""

import subprocess
import sys

import pytest

import dspy_structure


def test_public_exports():
    assert set(dspy_structure.__all__) <= set(dir(dspy_structure))
    for name in dspy_structure.__all__:
        assert getattr(dspy_structure, name) is not None
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = dspy_structure.unknown_name


def test_registry_layer_does_not_import_optuna():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from dspy_structure import ComponentRegistry, ModuleChoice, TypedModule, register, "
            "get_default_registry, fixed, resolve_program; "
            "import sys; assert 'optuna' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
