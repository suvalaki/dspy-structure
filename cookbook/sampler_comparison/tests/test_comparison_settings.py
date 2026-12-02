"""Offline inspection and explicit native Pydantic configuration boundaries."""

import sys
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import SecretStr, ValidationError
from pydantic_settings import CliApp

from dspy_structure_cookbook import settings as shared_settings
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings, MLflowSettings


def _capture_execute(monkeypatch):
    calls = []
    module = ModuleType("dspy_structure_cookbook_sampler_comparison.run")

    def execute(settings, *, callbacks):
        from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback

        assert len(callbacks) == 1 and isinstance(callbacks[0], StudyArtifactsCallback)
        calls.append(settings)

    module.execute = execute
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def _execution_options():
    return {"run": True, "target_percent": 85, "task": {"model": "task/real"}, "decision": {"model": "decision/real"}}


def test_defaults_are_inspection_only_provisional_and_do_not_inherit_recipe_driver_options():
    settings = ComparisonSettings()
    assert not settings.run and not settings.list and not settings.use_env
    assert settings.env_file is None and settings.target_percent is None
    assert settings.seeds == list(range(10))
    assert (settings.trials, settings.data_seed, settings.order_seed) == (39, 7, 17)
    assert (settings.selection_size, settings.test_size, settings.tpe_startup_trials, settings.history) == (
        100,
        200,
        10,
        None,
    )
    assert settings.failure_policy == "stop_run" and settings.log_level == "INFO"
    assert settings.output == Path("evidence/sampler-comparison-runs")
    assert settings.task.model == "task-model" and settings.decision.model == "decision-model"
    assert settings.task.base_url == "http://127.0.0.1:8000/v1"
    assert settings.decision.base_url == "http://127.0.0.1:8001"
    assert settings.task.cache is True and settings.decision.cache is False
    assert settings.mlflow == MLflowSettings()
    assert not settings.mlflow.enabled and settings.mlflow.tracking_uri is None
    assert settings.mlflow.log_traces and settings.mlflow.experiment_name == "AG News sampler comparison"
    assert settings.mlflow.log_traces_from_eval is True
    assert (
        not {"sampler", "call_penalty", "cache_dir", "n_jobs", "num_threads"} & ComparisonSettings.model_fields.keys()
    )
    other = ComparisonSettings()
    settings.seeds.append(99)
    settings.task.model = "changed"
    assert other.seeds == list(range(10)) and other.task.model == "task-model"


@pytest.mark.parametrize(
    "values",
    [
        {"target_percent": 0.85},
        {"target_percent": 1},
        {"target_percent": 101},
        {"target_percent": float("nan")},
        {"target_percent": float("inf")},
        {"trials": 0},
        {"wall_seconds": 600},
        {"seeds": []},
        {"seeds": [1, 1]},
        {"seeds": [-1]},
        {"seeds": [2**32]},
        {"seeds": [True]},
        {"data_seed": -1},
        {"order_seed": 2**32},
        {"selection_size": 0},
        {"test_size": 0},
        {"tpe_startup_trials": -1},
        {"history": -1},
        {"failure_policy": "ignore_everything"},
        {"sampler": "random"},
        {"call_penalty": 0.1},
        {"cache_dir": "cache"},
        {"n_jobs": 2},
        {"num_threads": 2},
    ],
)
def test_invalid_or_unfair_conditions_are_rejected_before_dispatch(values):
    with pytest.raises(ValidationError):
        ComparisonSettings(**values)


@pytest.mark.parametrize(
    "values, message",
    [
        ({"run": True}, "non-placeholder"),
        ({"run": True, "target_percent": 85}, "non-placeholder"),
        ({"run": True, "target_percent": 85, "task": {"model": "task/real"}}, "non-placeholder"),
        ({"run": True, "target_percent": 85, "decision": {"model": "decision/real"}}, "non-placeholder"),
        ({"run": True, "target_percent": 85, "task": {"model": "decision-model"}}, "non-placeholder"),
    ],
)
def test_execution_requires_both_model_ids(values, message):
    with pytest.raises(ValidationError, match=message):
        ComparisonSettings(**values)


def test_execution_and_native_cli_allow_the_full_budget_without_a_target(monkeypatch):
    calls = _capture_execute(monkeypatch)
    configured = CliApp.run(
        ComparisonSettings,
        cli_args=["--run", "--task.model", "task/real", "--decision.model", "decision/real"],
    )
    assert calls == [configured] and configured.run
    assert configured.target_percent is None and configured.trials == 39


@pytest.mark.parametrize("task_cache,decision_cache", [(False, False), (True, False), (False, True), (True, True)])
def test_native_cli_passes_each_lm_cache_setting_independently(monkeypatch, task_cache, decision_cache):
    calls = _capture_execute(monkeypatch)
    configured = CliApp.run(
        ComparisonSettings,
        cli_args=[
            "--task.cache" if task_cache else "--no-task.cache",
            "--decision.cache" if decision_cache else "--no-decision.cache",
        ],
    )
    assert calls == [configured]
    assert configured.task.cache is task_cache and configured.decision.cache is decision_cache


def test_native_cli_preserves_nested_defaults_and_dispatches_only_the_validated_object(monkeypatch):
    calls = _capture_execute(monkeypatch)
    settings = CliApp.run(
        ComparisonSettings,
        cli_args=[
            "--run",
            "--target-percent",
            "85",
            "--task.model",
            "task/real",
            "--decision.model",
            "decision/real",
            "--seeds",
            "[9,2]",
            "--failure-policy",
            "continue_provider",
            "--history",
            "0",
        ],
    )
    assert calls == [settings]
    assert settings.seeds == [9, 2] and settings.history == 0
    assert settings.failure_policy == "continue_provider"
    assert settings.task.cache is True and settings.decision.cache is False
    assert settings.decision.public_metadata()["generation"]["protocol"] == "systemone"


@pytest.mark.parametrize("arguments", [[], ["--use-env"], ["--list"], ["--run", "--list", "--use-env"]])
def test_inspection_ignores_external_sources_and_never_resolves_named_credentials(arguments, monkeypatch, tmp_path):
    calls = _capture_execute(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("inspection must not load a dotenv or resolve credentials")

    monkeypatch.setattr(shared_settings, "dotenv_values", forbidden)
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_TASK__MODEL", "unselected-environment-model")
    settings = CliApp.run(
        ComparisonSettings,
        cli_args=[*arguments, "--env-file", str(tmp_path / "missing.env"), "--task.api-key-env", "UNRESOLVED_NAME"],
    )
    assert calls == [settings]
    assert settings.task.model == "task-model"
    assert settings.task.api_key is None
    assert "UNRESOLVED_NAME" not in str(settings.public_settings())


def test_help_does_not_import_execution_or_load_selected_sources(monkeypatch, tmp_path, capsys):
    calls = _capture_execute(monkeypatch)
    with pytest.raises(SystemExit) as result:
        CliApp.run(ComparisonSettings, cli_args=["--help", "--env-file", str(tmp_path / "missing.env")])
    assert result.value.code == 0 and calls == []
    assert "--target-percent" in capsys.readouterr().out


def test_explicit_sources_use_native_precedence_with_mocked_dotenv_boundary(monkeypatch, tmp_path):
    selected = tmp_path / "selected.env"
    selected.touch()
    reads = []

    def fake_dotenv(path, *, interpolate):
        reads.append((path, interpolate))
        return {
            "DSPY_SAMPLER_COMPARISON_TASK__MODEL": "dotenv-task",
            "DSPY_SAMPLER_COMPARISON_TASK__TIMEOUT": "31",
            "DSPY_SAMPLER_COMPARISON_DECISION__MODEL": "dotenv-decision",
            "DSPY_SAMPLER_COMPARISON_TARGET_PERCENT": "87",
        }

    monkeypatch.setattr(shared_settings, "dotenv_values", fake_dotenv)
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_TASK__MODEL", "environment-task")
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_TARGET_PERCENT", "88")
    calls = _capture_execute(monkeypatch)
    settings = CliApp.run(
        ComparisonSettings,
        cli_args=["--run", "--use-env", "--env-file", str(selected), "--target-percent", "90"],
        task={"model": "constructor-task"},
    )
    assert calls == [settings] and reads == [(selected, False)]
    assert settings.task.model == "constructor-task" and settings.task.timeout == 31
    assert settings.decision.model == "dotenv-decision" and settings.target_percent == 90
    assert settings.task.cache is True and settings.decision.cache is False


def test_environment_cannot_authorize_execution_or_enable_itself(monkeypatch):
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_RUN", "true")
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_USE_ENV", "true")
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_TARGET_PERCENT", "85")
    monkeypatch.setenv("DSPY_SAMPLER_COMPARISON_TASK__MODEL", "environment-task")
    settings = ComparisonSettings(use_env=True)
    assert settings.run is False and settings.target_percent is None and settings.task.model == "task-model"
    with pytest.raises(ValidationError, match="non-placeholder"):
        ComparisonSettings(run=True)


def test_an_explicit_missing_dotenv_fails_without_dispatch(monkeypatch, tmp_path):
    calls = _capture_execute(monkeypatch)
    with pytest.raises(ValueError, match="explicitly selected env_file does not exist"):
        CliApp.run(ComparisonSettings, cli_args=["--run", "--env-file", str(tmp_path / "missing.env")])
    assert calls == []


def test_public_settings_round_trip_paths_and_remove_both_credential_fields():
    settings = ComparisonSettings(
        **{**_execution_options(), "run": False},
        env_file=Path("selected.env"),
    )
    settings.task.api_key = SecretStr("task-secret")
    settings.task.api_key_env = "TASK_SECRET_NAME"
    settings.decision.api_key = SecretStr("decision-secret")
    settings.decision.api_key_env = "DECISION_SECRET_NAME"
    public = settings.public_settings()
    assert public["env_file"] == "selected.env"
    assert public["task"]["model"] == "task/real"
    for role in ("task", "decision"):
        assert "api_key" not in public[role] and "api_key_env" not in public[role]
    assert "secret" not in str(public).lower()


def test_mlflow_cli_settings_are_structural_and_inspection_does_not_import_the_sdk(monkeypatch):
    calls = _capture_execute(monkeypatch)
    monkeypatch.setitem(sys.modules, "mlflow", None)
    configured = CliApp.run(
        ComparisonSettings,
        cli_args=[
            "--mlflow.enabled",
            "--mlflow.tracking-uri",
            "sqlite:///selected.db",
            "--mlflow.experiment-name",
            "Selected comparison",
            "--no-mlflow.log-traces-from-eval",
        ],
    )
    assert calls == [configured]
    assert configured.run is False and configured.mlflow.enabled is True
    assert configured.mlflow.tracking_uri == "sqlite:///selected.db"
    assert configured.mlflow.experiment_name == "Selected comparison"
    assert configured.public_settings()["mlflow"]["log_traces"] is True
    assert configured.public_settings()["mlflow"]["log_traces_from_eval"] is False


@pytest.mark.parametrize(
    "uri,normalized",
    [
        (None, None),
        ("sqlite:///tracking.db", "sqlite:///tracking.db"),
        ("sqlite:////absolute/tracking.db", "sqlite:////absolute/tracking.db"),
        ("http://localhost:5000/", "http://localhost:5000"),
        ("https://tracking.example/prefix/", "https://tracking.example/prefix"),
    ],
)
def test_tracking_uris_accept_explicit_local_or_http_backends_without_io(uri, normalized):
    assert MLflowSettings(tracking_uri=uri).tracking_uri == normalized


@pytest.mark.parametrize(
    "values",
    [
        {"tracking_uri": ""},
        {"tracking_uri": " http://localhost:5000"},
        {"tracking_uri": "https://user:secret@tracking.example"},
        {"tracking_uri": "https://tracking.example?token=secret"},
        {"tracking_uri": "https://tracking.example#secret"},
        {"tracking_uri": "file:///tracking"},
        {"tracking_uri": "sqlite://remote/tracking.db"},
        {"tracking_uri": "sqlite://"},
        {"tracking_uri": "http:///missing-host"},
        {"experiment_name": ""},
        {"experiment_name": " "},
        {"experiment_name": " padded "},
        {"start_server": True},
    ],
)
def test_mlflow_settings_reject_unsafe_or_unsupported_public_configuration(values):
    with pytest.raises(ValidationError) as error:
        MLflowSettings(**values)
    assert "input_value" not in str(error.value)


def test_removed_wall_clock_option_is_not_an_alias_or_cli_compatibility_path(monkeypatch):
    calls = _capture_execute(monkeypatch)
    assert "wall_seconds" not in ComparisonSettings.model_fields
    with pytest.raises(ValidationError, match="Extra inputs"):
        ComparisonSettings(wall_seconds=600)
    with pytest.raises(SystemExit) as error:
        CliApp.run(ComparisonSettings, cli_args=["--wall-seconds", "600"])
    assert error.value.code != 0 and calls == []
