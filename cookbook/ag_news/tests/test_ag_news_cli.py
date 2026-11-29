"""Offline installed entry points and independent imports for ag_news."""

import importlib
import os
import runpy
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ["ag_news"])
def test_single_recipe_never_imports_siblings_or_mutates_environment_on_repeated_builds(name, tmp_path):
    script = r"""
import importlib
import importlib.abc
import json
import os
import sys
import urllib.request

import dspy
from dspy_structure import get_default_registry, resolve_program

name = sys.argv[1]
package = "dspy_structure_cookbook_" + name
class RejectSiblings(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("dspy_structure_cookbook_") and not (fullname == package or fullname.startswith(package + ".")):
            raise AssertionError("Single recipe imported a sibling: " + fullname)
sys.meta_path.insert(0, RejectSiblings())
def forbidden(*args, **kwargs):
    raise AssertionError("Offline import/build requested network")
urllib.request.urlopen = forbidden
environment = dict(os.environ)
registry = get_default_registry().snapshot()
module = importlib.import_module(package + ".recipe")
settings = importlib.import_module(package + ".settings")
previous = None
for _ in range(3):
    imported = importlib.import_module(package)
    assert imported.build is module.build
    current = imported.build()
    assert current.name == name
    assert current.dataset.convert_row.__module__ == package + ".data"
    if previous is not None:
        assert current.registry is not previous.registry
        assert current.student is not previous.student
        assert current.references == previous.references
        previous.registry.clear()
        assert current.registry.snapshot().components
    for params in current.references.values():
        program = resolve_program(current.student, registry=current.registry, params=params)
        assert all(predictor.lm is None for _, predictor in program.named_predictors())
    previous = current
assert dict(os.environ) == environment
assert get_default_registry().snapshot() == registry
assert "datasets" not in sys.modules
print(json.dumps({"recipe": name, "isolated_builds": 3, "references": len(previous.references)}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, name],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert '"isolated_builds": 3' in result.stdout


@pytest.mark.parametrize("name", ["ag_news"])
@pytest.mark.parametrize("live_flags", [[], ["--run", "--use-env"]])
def test_recipe_native_main_and_settings_command_list_offline_even_with_run_flags(
    name, live_flags, tmp_path, monkeypatch, capsys
):
    from dspy_structure import get_default_registry
    from dspy_structure_cookbook import run, settings
    from dspy_structure_cookbook.common import Recipe

    def forbidden(*args, **kwargs):
        raise AssertionError("Listing must not read data, credentials, configuration files or providers")

    monkeypatch.setattr(settings, "dotenv_values", forbidden)
    monkeypatch.setattr(run, "build_lm", forbidden)
    monkeypatch.setattr(run, "resolve_credentials", forbidden)
    monkeypatch.setattr(run, "reserve_run", forbidden)
    monkeypatch.setattr(Recipe, "load_splits", forbidden)
    monkeypatch.setattr(sys, "argv", ["recipe", "--list", "--env-file", str(tmp_path / "missing.env"), *live_flags])
    module = importlib.import_module(f"dspy_structure_cookbook_{name}.__main__")
    before_environment = dict(os.environ)
    before_registry = get_default_registry().snapshot()
    module.main()
    assert capsys.readouterr().out.strip() == name
    assert dict(os.environ) == before_environment
    assert get_default_registry().snapshot() == before_registry
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["ag_news"])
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


@pytest.mark.parametrize("name", ["ag_news"])
def test_installed_task_cli_runs_outside_repository_without_loading_data(name, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "dspy_structure_cookbook_" + name, "--list"],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == [name]
