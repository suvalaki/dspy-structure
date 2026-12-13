"""Native offline MLflow scope ownership, direct grouping and error cleanup."""

import os

import mlflow
import optuna
import pytest
from mlflow.tracking._tracking_service.utils import _get_store

from dspy_structure_cookbook_hotpotqa.callbacks import Context, MLflowCallback


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    original = mlflow.get_tracking_uri()
    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    try:
        yield uri, client
    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        mlflow.flush_trace_async_logging()
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(original)


def test_native_direct_children_preserve_caller_experiment_and_active_run(tracking, tmp_path, monkeypatch):
    uri, client = tracking
    # Simulate a caller that explicitly selected an unrelated experiment.
    from mlflow.tracking import fluent

    caller_experiment = client.create_experiment("caller")
    monkeypatch.setattr(fluent, "_active_experiment_id", caller_experiment)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", caller_experiment)
    with mlflow.start_run(experiment_id=caller_experiment) as caller:
        callback = MLflowCallback(uri, "hotpot")
        with callback.scope(Context("study", tmp_path)):
            parent = callback.parent
            with callback.scope(Context("optimization", tmp_path, 17, "decision")):
                optimization = mlflow.active_run().info.run_id
                with callback.scope(Context("trial", tmp_path, 17, "decision", 2)):
                    trial = mlflow.active_run().info.run_id
                assert mlflow.active_run().info.run_id == optimization
                with callback.scope(Context("heldout", tmp_path, 17, "decision")):
                    heldout = mlflow.active_run().info.run_id
            assert mlflow.active_run().info.run_id == parent
        assert mlflow.active_run().info.run_id == caller.info.run_id
        assert fluent._active_experiment_id == caller_experiment
        assert callback.parent is callback._experiment_id is None
        assert mlflow.get_tracking_uri() == uri
        assert "mlflow.parentRunId" not in client.get_run(parent).data.tags
        for identifier in (optimization, trial, heldout):
            child = client.get_run(identifier)
            assert child.data.tags["mlflow.parentRunId"] == parent
            assert child.data.params["seed"] == "17"
            assert child.data.params["sampler"] == "decision"
            assert child.info.status == "FINISHED"
        assert client.get_run(trial).data.params["trial_number"] == "2"
        assert client.get_run(caller.info.run_id).info.status == "RUNNING"


def test_native_failed_child_and_study_are_closed_and_callback_reusable(tracking, tmp_path, monkeypatch):
    uri, client = tracking
    callback = MLflowCallback(uri, "hotpot-failure")

    def broken_params(*args, **kwargs):
        raise ValueError("logging failed")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow, "log_params", broken_params)
        with pytest.raises(ValueError, match="logging failed"):
            with callback.scope(Context("study", tmp_path)):
                parent = callback.parent
                with callback.scope(Context("trial", tmp_path, 7, "tpe", 0)):
                    pytest.fail("setup failure must prevent application execution")
    records = client.search_runs([client.get_run(parent).info.experiment_id])
    assert len(records) == 2
    assert all(record.info.status == "FAILED" for record in records)
    assert callback.parent is callback._experiment_id is None
    assert mlflow.active_run() is None
    with callback.scope(Context("study", tmp_path)):
        assert callback.parent is not None


def test_pruned_native_trial_is_killed(tracking, tmp_path):
    uri, client = tracking
    callback = MLflowCallback(uri, "hotpot-pruned")
    with callback.scope(Context("study", tmp_path)):
        with pytest.raises(optuna.TrialPruned):
            with callback.scope(Context("trial", tmp_path, 7, "random", 0)):
                trial = mlflow.active_run().info.run_id
                raise optuna.TrialPruned()
        assert client.get_run(trial).info.status == "KILLED"


def test_cleanup_error_cannot_replace_application_error(tracking, tmp_path, monkeypatch):
    uri, _ = tracking
    callback = MLflowCallback(uri, "hotpot-cleanup")
    native_end = mlflow.end_run

    def failing_end(*args, **kwargs):
        native_end(*args, **kwargs)
        raise OSError("termination acknowledgement failed")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow, "end_run", failing_end)
        with pytest.raises(ValueError, match="application") as caught:
            with callback.scope(Context("study", tmp_path)):
                raise ValueError("application")
    assert any("cleanup" in note for note in caught.value.__notes__)
    assert callback.parent is callback._experiment_id is None
    assert mlflow.active_run() is None


def test_cleanup_only_error_is_surfaced(tracking, tmp_path, monkeypatch):
    uri, _ = tracking
    callback = MLflowCallback(uri, "hotpot-cleanup-only")
    native_end = mlflow.end_run

    def failing_end(*args, **kwargs):
        native_end(*args, **kwargs)
        raise OSError("termination acknowledgement failed")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow, "end_run", failing_end)
        with pytest.raises(OSError, match="termination"):
            with callback.scope(Context("study", tmp_path)):
                pass
    assert callback.parent is callback._experiment_id is None


def test_scope_misuse_fails_without_closing_owned_or_unrelated_runs(tracking, tmp_path):
    uri, client = tracking
    callback = MLflowCallback(uri, "hotpot-ownership")
    with pytest.raises(RuntimeError, match="active study"):
        with callback.scope(Context("trial", tmp_path, 7, "random", 0)):
            pass
    with callback.scope(Context("study", tmp_path)):
        parent = callback.parent
        with pytest.raises(RuntimeError, match="already owns"):
            with callback.scope(Context("study", tmp_path)):
                pass
        assert callback.parent == parent
        assert client.get_run(parent).info.status == "RUNNING"


def test_ambient_run_id_is_not_resumed_and_is_restored(tracking, tmp_path, monkeypatch):
    uri, client = tracking
    experiment = client.create_experiment("historical")
    historical = client.create_run(experiment, tags={"untouched": "canary"})
    client.set_terminated(historical.info.run_id, status="FINISHED")
    before = client.get_run(historical.info.run_id).to_dictionary()
    monkeypatch.setenv("MLFLOW_RUN_ID", historical.info.run_id)
    callback = MLflowCallback(uri, "new-hotpot")
    with callback.scope(Context("study", tmp_path)):
        assert callback.parent != historical.info.run_id
        with callback.scope(Context("trial", tmp_path, 7, "decision", 0)):
            assert mlflow.active_run().info.run_id != historical.info.run_id
    assert os.environ["MLFLOW_RUN_ID"] == historical.info.run_id
    assert client.get_run(historical.info.run_id).to_dictionary() == before
