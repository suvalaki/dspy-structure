"""Comparison tables require complete, budget-compliant empirical records."""

import copy
import csv
import json
import runpy
import sys

import pytest
from pydantic_settings import CliApp

from dspy_structure_cookbook.catalog import TASK_NAMES
from dspy_structure_cookbook.summarize import Settings, summarize


def report(name):
    measured = {
        "quality_percent": 50.0,
        "mean_logical_lm_calls": 1.0,
        "prediction_failures": 0,
        "successful_calls_with_usage": 2,
        "cache_or_unreported_usage_calls": 0,
        "elapsed_seconds": 1.5,
    }
    return {
        "recipe": name,
        "status": "complete",
        "selection_metric_calls": 8,
        "metric_call_limit": 8,
        "replay_verified": True,
        "conditions": {"sampler": "tpe", "seed": 7, "selection_size": 2, "heldout_size": 2},
        "heldout_references": {label: copy.deepcopy(measured) for label in ("direct", "decomposed", "reviewed")},
        "heldout_selected": {**measured, "quality_percent": 75.0, "mean_logical_lm_calls": 2},
        "heldout_delta_vs_direct": 25.0,
        "best_params": {"root": "decomposed"},
    }


def populate(path, mutate=None):
    for name in TASK_NAMES:
        data = report(name)
        if mutate is not None and name == "sst2":
            mutate(data)
        destination = path / name / "tpe-seed7.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(data), encoding="utf-8")


def test_five_dataset_comparisons_and_strategy_rows_are_derived_from_reports(tmp_path):
    source = tmp_path / "source"
    populate(source)
    rows = summarize(source, tmp_path / "tables")
    assert len(rows) == 5
    assert {row["Task"] for row in rows} == set(TASK_NAMES)
    assert all(row["Delta points"] == "+25.00" and row["Calls/example"] == "2.00" for row in rows)
    with (tmp_path / "tables" / "strategies.csv").open(newline="", encoding="utf-8") as handle:
        strategies = list(csv.DictReader(handle))
    assert len(strategies) == 20
    assert {row["Strategy"] for row in strategies} == {"direct", "decomposed", "reviewed", "selected"}


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        (lambda data: data.update(status="selection_in_progress"), "Incomplete experiment"),
        (lambda data: data.update(selection_metric_calls=9), "budget exceeded"),
        (lambda data: data.update(replay_verified=False), "Replay topology"),
        (lambda data: data["heldout_references"].pop("reviewed"), "Missing reference"),
    ],
)
def test_invalid_or_incomplete_evidence_is_not_published_as_a_result(tmp_path, mutation, diagnostic):
    populate(tmp_path / "source", mutation)
    with pytest.raises(ValueError, match=diagnostic):
        summarize(tmp_path / "source", tmp_path / "tables")
    assert not (tmp_path / "tables" / "comparison.csv").exists()


def test_missing_dataset_blocks_completion_of_five_task_summary(tmp_path):
    with pytest.raises(ValueError, match="Missing measured results"):
        summarize(tmp_path, tmp_path / "tables")


def test_summary_native_settings_cli_ignores_environment_and_repeated_runs_replace_identical_tables(
    tmp_path, monkeypatch, capsys
):
    source, destination = tmp_path / "source", tmp_path / "tables"
    populate(source)
    monkeypatch.setenv("SOURCE", "forbidden-ambient-source")
    monkeypatch.setenv("OUTPUT", "forbidden-ambient-output")
    arguments = ["--source", str(source), "--output", str(destination)]
    settings = CliApp.run(Settings, cli_args=arguments)
    assert settings.source == source
    assert settings.output == destination
    assert len(json.loads(capsys.readouterr().out)) == 5
    contents = {path.name: path.read_bytes() for path in destination.iterdir()}
    CliApp.run(Settings, cli_args=arguments)
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == contents
    assert len(json.loads(capsys.readouterr().out)) == 5


def test_summary_cli_help_stays_offline_and_does_not_read_reports(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Help must not summarize reports")

    monkeypatch.setattr("dspy_structure_cookbook.summarize.summarize", forbidden)
    with pytest.raises(SystemExit) as error:
        CliApp.run(Settings, cli_args=["--help"])
    assert error.value.code == 0
    assert "--source" in capsys.readouterr().out


def test_installed_summary_module_guard_runs_cli_and_generates_actual_tables(tmp_path, monkeypatch, capsys):
    source, destination = tmp_path / "source", tmp_path / "tables"
    populate(source)
    module_name = "dspy_structure_cookbook.summarize"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(sys, "argv", ["summarize", "--source", str(source), "--output", str(destination)])
    namespace = runpy.run_module(module_name, run_name="__main__", alter_sys=True)
    assert namespace["__name__"] == "__main__"
    rows = json.loads(capsys.readouterr().out)
    assert {row["Task"] for row in rows} == set(TASK_NAMES)
    with (destination / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 5
    with (destination / "strategies.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 20
