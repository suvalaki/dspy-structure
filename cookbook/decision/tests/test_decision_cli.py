"""Offline installed entry points and independent imports for decision."""

import runpy
import sys

import pytest


@pytest.mark.parametrize("name", ["decision"])
def test_installed_recipe_module_guard_invokes_its_native_cli_in_process(name, tmp_path, monkeypatch, capsys):
    from dspy_structure_cookbook import settings

    def forbidden(*args, **kwargs):
        raise AssertionError("Module listing must not read dotenv or construct a provider")

    module_name = f"dspy_structure_cookbook_{name}.__main__"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(sys, "argv", ["recipe", "--list", "--env-file", str(tmp_path / "missing.env")])
    monkeypatch.setattr(settings, "dotenv_values", forbidden)
    monkeypatch.setattr(settings, "build_lm", forbidden)
    namespace = runpy.run_module(module_name, run_name="__main__", alter_sys=True)
    assert namespace["__name__"] == "__main__"
    assert capsys.readouterr().out.strip() == ("boolq" if name == "decision" else name)
    assert not list(tmp_path.iterdir())
