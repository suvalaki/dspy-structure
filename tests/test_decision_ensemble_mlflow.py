"""Native autologging retains the pooled parent and every ensemble member."""

import os
import socket
import subprocess
import sys

import dspy
import mlflow
import optuna
import pytest
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

from dspy_structure.decision import ContractContext
from dspy_structure.ensemble import BalancedPermutations, EnsembleDecisionPredictor, EnsembleDecisionSampler
from tests.test_architecture_middleware import architecture_registry
from tests.test_decision_ensemble import install_native_provider, signature
from tests.test_registry_build import Task
from tests.test_upstream_decision import provider_lm


def _trace_probe(tmp_path, monkeypatch, mode):
    """Run normal autolog setup outside pytest's thread-local DSPy context."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")

    def forbidden(*args, **kwargs):
        raise AssertionError("Native trace test forbids real network requests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    dspy.configure_cache(enable_memory_cache=True, enable_disk_cache=False)
    uri = "sqlite:///" + (tmp_path / "ensemble.db").as_posix()
    previous_uri = mlflow.get_tracking_uri()
    previous_config = dict(AUTOLOGGING_INTEGRATIONS.get("dspy", {"disable": True}))
    previous_callbacks = list(dspy.settings.callbacks)
    previous_usage = dspy.settings.track_usage
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    try:
        mlflow.set_tracking_uri(uri)
        experiment = mlflow.create_experiment("ensemble-test", artifact_location=(tmp_path / "artifacts").as_uri())
        mlflow.dspy.autolog(
            log_traces=True,
            log_traces_from_eval=mode == "evaluation",
            log_evals=mode == "evaluation",
            log_compiles=False,
        )
        predictor = EnsembleDecisionPredictor(signature(), n=3, permutation=BalancedPermutations())
        predictor.set_lm(lm)
        if mode == "evaluation":
            # Native Ensemble.compile is optimizer-instrumented. Compiling on
            # every forward used to reset the owner's evaluation callback and
            # leave its MLflow run open. Constructor-time compilation must not.
            mlflow.set_experiment(experiment_id=experiment)
            example = dspy.Example(evidence="A fixed task.", reference="a").with_inputs("evidence")
            result = dspy.Evaluate(
                devset=[example],
                metric=lambda gold, prediction, trace=None: float(prediction.selection.value == gold.reference),
                num_threads=1,
                max_errors=1,
                display_progress=False,
                display_table=False,
            )(predictor)
            assert result.score == 100 and len(requests) == 3
            assert mlflow.active_run() is None
            records = mlflow.MlflowClient().search_runs([experiment])
            assert len(records) == 1 and records[0].info.status == "FINISHED"
            return
        with mlflow.start_run(experiment_id=experiment) as run:
            if mode == "sampler":
                registry, _ = architecture_registry()
                sampler = EnsembleDecisionSampler(
                    lm=lm, n=3, permutation=BalancedPermutations(), middleware=(ContractContext(),)
                )
                study = optuna.create_study(sampler=sampler)
                trial = study.ask()
                registry.build(Task, trial)
                study.tell(trial, 1.0)
                probabilities = sampler.decisions[trial.number]["root"]["probabilities"]
                assert sampler.decision_calls == 1
            else:
                result = predictor(evidence="One unchanged task, three presentation orders.")
                probabilities = result.selection.probabilities
        mlflow.flush_trace_async_logging()
        traces = mlflow.search_traces(locations=[experiment], return_type="list")
        assert len(requests) == 3 and len(traces) == 1
        trace = traces[0]
        assert trace.info.request_metadata["mlflow.sourceRun"] == run.info.run_id
        roots = [span for span in trace.data.spans if span.parent_id is None]
        assert len(roots) == 1 and roots[0].name == "EnsembleDecisionPredictor.forward"
        members = [span for span in trace.data.spans if span.name == "Predict.forward"]
        calls = [span for span in trace.data.spans if span.name == "LM.__call__"]
        dispatchers = [span for span in trace.data.spans if span.name == "EnsembledProgram.forward"]
        assert len(dispatchers) == 1 and dispatchers[0].parent_id == roots[0].span_id
        assert len(members) == len(calls) == 3
        assert all(span.parent_id == dispatchers[0].span_id for span in members)
        assert all(span.parent_id in {member.span_id for member in members} for span in calls)
        assert roots[0].outputs["selection"]["probabilities"] == pytest.approx(probabilities)
        assert probabilities == pytest.approx(dict.fromkeys(("a", "b", "c"), 1 / 3))
    finally:
        lm.close()
        mlflow.flush_trace_async_logging()
        mlflow.dspy.autolog(**previous_config)
        dspy.settings.configure(callbacks=previous_callbacks, track_usage=previous_usage)
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(previous_uri)


@pytest.mark.parametrize("mode", ["predictor", "sampler", "evaluation"])
def test_native_autologging_groups_all_members_and_pooled_output(tmp_path, mode):
    # A fresh process matches script-level autolog setup and avoids inheriting
    # the per-test thread-local DSPy context or a previous integration's tracer.
    code = """
from pathlib import Path
from pytest import MonkeyPatch
from tests.test_decision_ensemble_mlflow import _trace_probe
with MonkeyPatch.context() as monkeypatch:
    _trace_probe(Path(__import__('sys').argv[1]), monkeypatch, __import__('sys').argv[2])
"""
    env = dict(os.environ, MLFLOW_DISABLE_TELEMETRY="true", MLFLOW_DISABLE_AGENT_HINT="1")
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), mode], env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
