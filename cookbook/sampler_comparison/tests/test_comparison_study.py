"""The cookbook script owns explicit native cache setup and execution gating."""

import json

import dspy
import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from pydantic import ValidationError

from dspy_structure_cookbook_sampler_comparison import run, study


def configuration(tmp_path, **changes):
    configured = settings(run=True, seeds=[7], selection_size=1, test_size=1, target_percent=None, trials=2)
    configured.task.cache = True
    configured.output = tmp_path / "output"
    values = configured.model_dump(mode="json")
    values.update(changes)
    target = tmp_path / "study.json"
    target.write_text(json.dumps(values), encoding="utf-8")
    return target


@pytest.mark.parametrize("flags,changes", [([], {}), (["--run"], {"list": True})])
def test_script_inspection_never_configures_cache_or_loads_data(tmp_path, monkeypatch, capsys, flags, changes):
    target = configuration(tmp_path, **changes)
    cache_dir = tmp_path / "cache"
    previous = dspy.cache
    monkeypatch.setenv("RUN", "true")  # Ambient settings cannot authorize inference.

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection must not configure a cache or load data")

    monkeypatch.setattr(study.dspy, "configure_cache", forbidden)
    result = study.main(["--settings-file", str(target), "--cache-dir", str(cache_dir), *flags], data_loader=forbidden)
    assert isinstance(result, run.Plan) and result.task.cache and not result.decision.cache
    assert dspy.cache is previous and not cache_dir.exists() and not (tmp_path / "output").exists()
    capsys.readouterr()


def test_script_configures_native_cache_once_before_running_all_sampler_studies(tmp_path, monkeypatch):
    target = configuration(tmp_path)
    cache_dir = tmp_path / "cache"
    provider = NativeProviderFactory(monkeypatch)
    native_execute = study.execute
    configured_caches = []

    def execute(settings, **kwargs):
        # The visible script setup has already happened, before any study/client.
        configured_caches.append(dspy.cache)
        assert dspy.cache.disk_cache_dir == str(cache_dir)
        assert dspy.cache.enable_disk_cache and dspy.cache.enable_memory_cache
        return native_execute(settings, **kwargs, lm_factory=provider, decision_lm_factory=provider)

    monkeypatch.setattr(study, "execute", execute)
    try:
        report = study.main(
            ["--settings-file", str(target), "--cache-dir", str(cache_dir), "--run"],
            data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        )
        assert report.status == "complete" and report.observed_runs == 3
        assert all(result.attempts == result.completed_evaluations == 2 for result in report.runs)
        assert configured_caches == [dspy.cache] and cache_dir.exists()
        assert all(
            client.cache == config.cache
            for client, config in zip(provider.clients, provider.configurations, strict=True)
        )
    finally:
        dspy.cache.disk_cache.close()


def test_script_revalidates_explicit_run_before_cache_setup(tmp_path, monkeypatch):
    target = configuration(tmp_path, task={"model": "task-model"})

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid run cannot configure cache or execute")

    monkeypatch.setattr(study.dspy, "configure_cache", forbidden)
    monkeypatch.setattr(study, "execute", forbidden)
    with pytest.raises(ValidationError, match="non-placeholder"):
        study.main(["--settings-file", str(target), "--cache-dir", str(tmp_path / "cache"), "--run"])


def test_script_help_does_not_read_configuration(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        study.main(["--help"])
    assert error.value.code == 0
    assert "--settings-file" in capsys.readouterr().out
