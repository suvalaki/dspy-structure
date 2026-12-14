"""Explicit CLI execution gates and application-owned native cache setup."""

import importlib
import json

import dspy
import pytest
from pydantic import SecretStr, ValidationError

from dspy_structure_cookbook.settings import DecisionLMSettings
from dspy_structure_cookbook_hotpotqa import study
from dspy_structure_cookbook_hotpotqa.callbacks import MLflowCallback, StudyArtifactsCallback
from dspy_structure_cookbook_hotpotqa.error_policy import ScoreFailure
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace
from dspy_structure_cookbook_hotpotqa.objective_reporting import ConditionalObjective, mean_score
from dspy_structure_cookbook_hotpotqa.reporting import StudyReport
from dspy_structure_cookbook_hotpotqa.settings import HotpotSettings, TaskLMSettings


def test_inspection_ignores_environment_run_and_never_initializes_cache_or_models(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUN", "true")
    monkeypatch.setenv("DECISION", '{"model":"ambient-model"}')

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection must not initialize runtime services")

    monkeypatch.setattr(dspy, "configure_cache", forbidden)
    result = study.main(["--task.provider", "ollama"])
    assert result["settings"]["run"] is False
    assert result["settings"]["task"]["provider"] == "ollama"
    assert result["architecture_count"] == len(result["architectures"]) == 192
    assert json.loads(capsys.readouterr().out)["architecture_count"] == 192
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("with_mlflow", [False, True])
def test_execution_explicitly_configures_native_cache_and_constructs_callbacks(
    tmp_path, monkeypatch, with_mlflow, capsys
):
    calls = []
    cache = tmp_path / "native-cache"

    def cache_setup(**kwargs):
        calls.append(("cache", kwargs))

    def execute(settings, *, callbacks, error_policy):
        assert isinstance(error_policy, ScoreFailure)
        calls.append(("execute", settings, callbacks))
        return StudyReport(
            settings=settings.public_settings(),
            seeds=tuple(settings.seeds),
            trial_limit=settings.trials,
            portfolio_sha256="0" * 64,
            status="completed",
        )

    monkeypatch.setattr(dspy, "configure_cache", cache_setup)
    monkeypatch.setattr(study, "execute", execute)
    if with_mlflow:
        import mlflow

        native_dspy = importlib.import_module("mlflow.dspy")
        monkeypatch.setattr(mlflow, "dspy", native_dspy)
        monkeypatch.setattr(native_dspy, "autolog", lambda **kwargs: calls.append(("autolog", kwargs)))
    args = ["--run", "--decision.model", "explicit-offline-decision", "--cache-dir", str(cache)]
    if with_mlflow:
        args += ["--mlflow-uri", "http://127.0.0.1:5000", "--no-decision-traces"]
    result = study.main(args)
    assert result.status == "completed"
    assert calls[0] == ("cache", {"enable_memory_cache": True, "enable_disk_cache": True, "disk_cache_dir": str(cache)})
    invocation = calls[-1]
    assert invocation[0] == "execute" and invocation[1].run is True
    assert isinstance(invocation[2][-1], StudyArtifactsCallback)
    assert len(invocation[2]) == (2 if with_mlflow else 1)
    if with_mlflow:
        assert isinstance(invocation[2][0], MLflowCallback)
        assert isinstance(invocation[2][0].objective, ConditionalObjective)
        assert invocation[2][0].objective.aggregate is mean_score
        assert invocation[2][0].objective.scale == 100
        assert calls[1] == (
            "autolog",
            {"log_traces": False, "log_traces_from_eval": False, "log_compiles": False, "log_evals": False},
        )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_script_native_disk_cache_is_explicit_and_test_temporary_only(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    seen = []

    def execute(settings, *, callbacks, error_policy):
        seen.append(dspy.cache)
        assert dspy.cache.enable_memory_cache and dspy.cache.enable_disk_cache
        assert cache.exists()
        return StudyReport(
            settings=settings.public_settings(),
            seeds=tuple(settings.seeds),
            trial_limit=settings.trials,
            portfolio_sha256="0" * 64,
            status="completed",
        )

    monkeypatch.setattr(study, "execute", execute)
    study.main(["--run", "--decision.model", "offline-native", "--cache-dir", str(cache)])
    assert len(seen) == 1
    # The package fixture closes this temporary disk cache and restores the
    # caller's original native cache; the real user's disk cache is never read.


def test_traced_script_explicitly_enables_first_task_trace(tmp_path, monkeypatch):
    import mlflow

    seen = []
    monkeypatch.setattr(dspy, "configure_cache", lambda **kwargs: None)
    monkeypatch.setattr(mlflow.dspy, "autolog", lambda **kwargs: None)

    def execute(settings, *, callbacks, error_policy):
        seen.extend(callbacks)
        return StudyReport(
            settings=settings.public_settings(),
            seeds=tuple(settings.seeds),
            trial_limit=settings.trials,
            portfolio_sha256="0" * 64,
            status="completed",
        )

    monkeypatch.setattr(study, "execute", execute)
    study.main(["--run", "--decision.model", "offline", "--mlflow-uri", "http://127.0.0.1:5000"])
    assert [type(callback) for callback in seen] == [MLflowCallback, FirstTaskTrace, StudyArtifactsCallback]


@pytest.mark.parametrize(
    "updates,match",
    [
        ({"seeds": [1, 1]}, "unique"),
        ({"seeds": []}, "at least"),
        ({"seeds": [-1]}, "greater than"),
        ({"run": True}, "explicit native decision"),
        ({"mlflow_uri": "http://user:secret@localhost:5000"}, "credentials"),
        ({"mlflow_uri": "http://localhost:5000?token=bad"}, "credentials"),
        ({"mlflow_uri": "http://localhost:5000#fragment"}, "credentials"),
        ({"mlflow_uri": "file:///tmp/tracking"}, "HTTP"),
        ({"trials": 0}, "greater than"),
        ({"selection_size": True}, "valid integer"),
        ({"seeds": [True]}, "valid integer"),
    ],
)
def test_invalid_settings_fail_before_runtime(updates, match):
    with pytest.raises(ValidationError, match=match):
        HotpotSettings(**updates)


@pytest.mark.parametrize("uri", [None, "http://127.0.0.1:5000", "https://tracking.example", "sqlite:///local.db"])
def test_valid_tracking_destinations_are_explicit(uri):
    assert HotpotSettings(mlflow_uri=uri).mlflow_uri == uri


def test_public_settings_omit_keys_and_environment_lookup_names():
    settings = HotpotSettings(
        task=TaskLMSettings(api_key=SecretStr("not-a-real-task-key"), api_key_env="TASK_LOOKUP"),
        decision=DecisionLMSettings(api_key=SecretStr("not-a-real-decision-key"), api_key_env="DECISION_LOOKUP"),
    )
    public = settings.public_settings()
    assert "api_key" not in public["task"] and "api_key_env" not in public["task"]
    assert "api_key" not in public["decision"] and "api_key_env" not in public["decision"]
    assert "not-a-real" not in json.dumps(public) and "LOOKUP" not in json.dumps(public)


def test_module_entrypoint_dispatches_to_the_same_explicit_cli(monkeypatch):
    import runpy

    calls = []
    monkeypatch.setattr(study, "main", lambda: calls.append("main"))
    runpy.run_module("dspy_structure_cookbook_hotpotqa", run_name="__main__")
    assert calls == ["main"]


def test_real_cli_parses_explicit_numeric_bounds_without_inference():
    result = study.main(
        [
            "--selection-size",
            "4",
            "--test-size",
            "4",
            "--trials",
            "3",
            "--tpe-startup-trials",
            "1",
            "--data-seed",
            "0",
            "--order-seed",
            "17",
            "--seeds",
            "[7]",
        ]
    )
    assert result["settings"]["selection_size"] == result["settings"]["test_size"] == 4
    assert result["settings"]["trials"] == 3 and result["settings"]["data_seed"] == 0
    assert result["settings"]["order_seed"] == 17 and result["settings"]["seeds"] == [7]
