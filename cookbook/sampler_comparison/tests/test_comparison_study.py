"""The cookbook script owns explicit native cache setup and execution gating."""

import json
import os
import subprocess
import sys
import textwrap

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
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection must not configure a cache or load data")

    monkeypatch.setattr(study.dspy, "configure_cache", forbidden)
    result = study.main(
        [
            "--settings-file",
            str(target),
            "--cache-dir",
            str(cache_dir),
            "--data-file",
            str(tmp_path / "missing.json"),
            *flags,
        ],
        data_loader=forbidden,
    )
    assert isinstance(result, run.Plan) and result.task.cache and not result.decision.cache
    assert dspy.cache is previous and not cache_dir.exists() and not (tmp_path / "output").exists()
    assert os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] == "true"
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


def test_script_data_file_resplits_the_cached_pool_for_each_seed_without_dataset_loading(tmp_path, monkeypatch):
    from test_seeded_data import frozen_pool

    target = configuration(tmp_path, seeds=[2, 5], selection_size=4, test_size=8, trials=1)
    data_file = tmp_path / "frozen.json"
    frozen_pool(data_file)
    cache_dir = tmp_path / "cache"
    provider = NativeProviderFactory(monkeypatch)
    native_execute = study.execute

    def execute(options, **kwargs):
        return native_execute(options, **kwargs, lm_factory=provider, decision_lm_factory=provider)

    monkeypatch.setattr(study, "execute", execute)
    try:
        report = study.main(
            [
                "--settings-file",
                str(target),
                "--cache-dir",
                str(cache_dir),
                "--data-file",
                str(data_file),
                "--run",
            ],
        )
        assert report.status == "complete" and report.observed_runs == 6
        assert set(report.data) == {2, 5}
        assert [report.data[seed].data_seed for seed in (2, 5)] == [9, 12]
        assert all(identity.source == "cached_pool" for identity in report.data.values())
        assert report.data[2].selection_sha256 != report.data[5].selection_sha256
        for identity in report.data.values():
            assert set(identity.selection_ids).isdisjoint(identity.heldout_ids)
            assert all(
                identifier.startswith("eligible-") for identifier in (*identity.selection_ids, *identity.heldout_ids)
            )
        assert all("calibration-reserved" not in json.dumps(context) for context in provider.contexts)
        assert cache_dir.exists()
    finally:
        if dspy.cache.enable_disk_cache:
            dspy.cache.disk_cache.close()


def test_script_rejects_two_explicit_data_sources_before_cache_setup(tmp_path, monkeypatch):
    target = configuration(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Conflicting data sources cannot configure cache or load data")

    monkeypatch.setattr(study.dspy, "configure_cache", forbidden)
    with pytest.raises(ValueError, match="not both"):
        study.main(
            [
                "--settings-file",
                str(target),
                "--cache-dir",
                str(tmp_path / "unused-cache"),
                "--data-file",
                str(tmp_path / "missing.json"),
                "--run",
            ],
            data_loader=forbidden,
        )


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


@pytest.mark.parametrize("mlflow", [{"enabled": False}, {"enabled": True, "log_traces": False}])
def test_script_leaves_trace_export_setting_alone_without_tracing(tmp_path, monkeypatch, mlflow):
    target = configuration(tmp_path, mlflow=mlflow)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    monkeypatch.setattr(study.dspy, "configure_cache", lambda **kwargs: None)
    monkeypatch.setattr(study, "execute", lambda *args, **kwargs: None)
    study.main(["--settings-file", str(target), "--cache-dir", str(tmp_path / "cache"), "--run"])
    assert os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] == "true"


def test_script_native_autolog_scores_every_fast_trace_in_fresh_process(tmp_path):
    # The exporter reads this native flag once. A new process exercises real
    # application startup independently of other tests' existing trace providers.
    target = configuration(tmp_path, mlflow={"enabled": True})
    script = textwrap.dedent("""
        import json, socket, sys
        from pathlib import Path

        def forbidden(*args, **kwargs):
            raise AssertionError("Offline trace regression forbids every network request")

        socket.socket.connect = socket.socket.connect_ex = socket.create_connection = forbidden
        import dspy
        import mlflow
        from mlflow.tracking import MlflowClient
        from dspy_structure_cookbook_sampler_comparison import study

        class Article(dspy.Module):
            def forward(self, context, question):
                return dspy.Prediction(answer="world")

        def metric(example, prediction):
            return float(example.answer == prediction.answer)

        def execute(settings, **kwargs):
            root = Path.cwd()
            uri = "sqlite:///" + (root / "trace-regression.db").as_posix()
            mlflow.set_tracking_uri(uri)
            experiment = mlflow.create_experiment(
                "fast-native-traces", artifact_location=(root / "artifacts").as_uri()
            )
            mlflow.set_experiment(experiment_id=experiment)
            mlflow.dspy.autolog(log_compiles=False, log_evals=True, log_traces=True, log_traces_from_eval=True)
            rows = [dspy.Example(context=str(i), question="topic?", answer="world").with_inputs(
                "context", "question") for i in range(60)]
            with mlflow.start_run() as run:
                result = dspy.Evaluate(devset=rows, metric=metric, num_threads=1,
                    display_progress=False, display_table=False)(Article())
            mlflow.flush_trace_async_logging()
            traces = MlflowClient(tracking_uri=uri).search_traces(
                locations=[experiment], run_id=run.info.run_id, max_results=100)
            assert len(traces) == 60
            for trace in traces:
                assessments = [a for a in trace.info.assessments if a.name == "metric"]
                assert len(assessments) == 1 and assessments[0].feedback.value == 1.0
            assert result.score == 100
            print(json.dumps({"articles": len(traces), "scored": 60, "accuracy": result.score}))

        study.execute = execute
        try:
            study.main(["--settings-file", sys.argv[1], "--cache-dir", str(Path.cwd() / "cache"), "--run"])
        finally:
            dspy.cache.disk_cache.close()
    """)
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
        # The application must override an ambient async setting before tracing.
        "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "true",
    }
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script, str(target)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '"scored": 60' in completed.stdout
