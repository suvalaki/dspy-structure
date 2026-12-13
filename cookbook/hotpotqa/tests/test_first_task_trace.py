"""First-example audits retain native spans without extra task execution."""

import json

import dspy
import mlflow
import optuna
import pytest
from dspy.utils.callback import BaseCallback
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

from dspy_structure_cookbook_hotpotqa import run
from dspy_structure_cookbook_hotpotqa.callbacks import Callback, Context, MLflowCallback
from dspy_structure_cookbook_hotpotqa.data import load_data
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace, _FirstPrediction
from dspy_structure_cookbook_hotpotqa.portfolio import build_comparison


@pytest.fixture
def traced(tmp_path, monkeypatch):
    """Use only a temporary native SQLite store and restore caller settings."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    previous_uri = mlflow.get_tracking_uri()
    previous_config = dict(AUTOLOGGING_INTEGRATIONS.get("dspy", {"disable": True}))
    previous_callbacks = list(dspy.settings.callbacks)
    previous_usage = dspy.settings.track_usage
    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.create_experiment("first-task", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.dspy.autolog(log_traces=True, log_traces_from_eval=False, log_compiles=False, log_evals=False)
    try:
        yield experiment
    finally:
        mlflow.flush_trace_async_logging()
        while mlflow.active_run() is not None:
            mlflow.end_run(status="KILLED")
        mlflow.dspy.autolog(**previous_config)
        dspy.settings.configure(callbacks=previous_callbacks, track_usage=previous_usage)
        _get_store(uri)._dispose_engine()
        mlflow.set_tracking_uri(previous_uri)


class Leaf(dspy.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.fail_question = None

    def forward(self, question, context):
        self.calls.append(question)
        if question == self.fail_question:
            raise ValueError("task failed")
        return dspy.Prediction(answer="wrong" if question == "first" else "right", supporting_facts=[("Page", 0)])


class Task(dspy.Module):
    def __init__(self):
        super().__init__()
        self.child = Leaf()

    def forward(self, question, context):
        return self.child(question=question, context=context)


def examples():
    return [
        dspy.Example(
            question=question,
            context=[("Page", ["Only task evidence."])],
            answer=answer,
            supporting_facts=[("Page", 0)],
        ).with_inputs("question", "context")
        for question, answer in (("first", "secret-reference"), ("second", "right"), ("third", "right"))
    ]


def traces(experiment):
    mlflow.flush_trace_async_logging()
    return mlflow.search_traces(locations=[experiment], return_type="list")


def test_first_prediction_replay_preserves_supplied_usage_without_module_frame():
    supplied = dspy.Prediction(answer="right", supporting_facts=[("Page", 0)])
    usage = {"offline-model": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
    supplied.set_lm_usage(usage)
    task = Task()
    replay = _FirstPrediction(task, supplied)
    frames = []

    class ObserveFrames(BaseCallback):
        def on_module_start(self, call_id, instance, inputs):
            frames.append(instance)

    with dspy.context(track_usage=True, callbacks=[ObserveFrames()]):
        result = dspy.Evaluate(
            devset=examples()[:2],
            metric=lambda example, prediction: 1.0,
            num_threads=1,
            max_errors=1,
            display_progress=False,
            display_table=False,
        )(replay)
    assert result.results[0][1] is supplied
    assert supplied.get_lm_usage() == usage
    assert task.child.calls == ["second"]
    assert frames == [task, task.child]


def test_audited_evaluation_preserves_native_prediction_usage_and_call_ancestry(traced, tmp_path):
    usage = {"offline-model": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}

    class UsageLeaf(Leaf):
        def forward(self, question, context):
            dspy.settings.usage_tracker.add_usage("offline-model", usage["offline-model"])
            return super().forward(question, context)

    class UsageTask(Task):
        def __init__(self):
            super().__init__()
            self.child = UsageLeaf()

    observed = []
    frames = []

    class ObservePredictions(Callback):
        def evaluation(self, context, evaluator):
            def inspect(program, rows):
                result = evaluator(program, rows)
                observed.append([prediction.get_lm_usage() for _, prediction, _ in result.results])
                return result

            return inspect

    class ObserveFrames(BaseCallback):
        def on_module_start(self, call_id, instance, inputs):
            frames.append(type(instance).__name__)

    context = Context("trial", tmp_path, 7, "random", 0)
    baseline, audited = UsageTask(), UsageTask()
    with mlflow.start_run(experiment_id=traced):
        with dspy.context(track_usage=True, callbacks=[*dspy.settings.callbacks, ObserveFrames()]):
            before = run.evaluate(baseline, examples(), callbacks=(ObservePredictions(),), context=context)
            after = run.evaluate(
                audited, examples(), callbacks=(FirstTaskTrace(), ObservePredictions()), context=context
            )
    assert before == after
    assert observed == [[usage] * 3, [usage] * 3]
    assert baseline.child.calls == audited.child.calls == ["first", "second", "third"]
    assert frames == ["UsageTask", "UsageLeaf"] * 6


def test_first_trace_contains_nested_task_and_correct_reference_score_only(traced, tmp_path, monkeypatch):
    task = Task()
    metric_calls = []
    native_metric = run.metric

    def observed_metric(example, prediction):
        metric_calls.append(example.question)
        return native_metric(example, prediction)

    monkeypatch.setattr(run, "metric", observed_metric)
    callback = FirstTaskTrace()
    with mlflow.start_run(experiment_id=traced) as active:
        report = run.evaluate(task, examples(), callbacks=(callback,), context=Context("trial", tmp_path, 7, "tpe", 0))
    assert task.child.calls == metric_calls == ["first", "second", "third"]
    assert report.answer_f1 == pytest.approx(200 / 3)
    assert report.examples == report.valid_predictions == 3
    recorded = traces(traced)
    assert len(recorded) == 1
    trace = recorded[0]
    assert trace.info.request_metadata["mlflow.sourceRun"] == active.info.run_id
    root = next(span for span in trace.data.spans if span.parent_id is None)
    assert root.name == "Task.forward"
    assert root.inputs["question"] == "first" and root.outputs["answer"] == "wrong"
    assert [span.name for span in trace.data.spans] == ["Task.forward", "Leaf.forward"]
    assert "secret-reference" not in json.dumps([span.inputs for span in trace.data.spans])
    expected = [a for a in trace.info.assessments if a.name == "expected_answer"]
    scores = [a for a in trace.info.assessments if a.name == "metric"]
    assert len(expected) == len(scores) == 1
    assert expected[0].expectation.value == "secret-reference"
    # The subsequent two correct answers must not overwrite this wrong answer.
    assert scores[0].feedback.value == 0
    assert trace.info.tags["trace_role"] == "task" and trace.info.tags["split"] == "selection"


def test_first_example_resets_for_each_trial_and_heldout(traced, tmp_path):
    task, callback = Task(), FirstTaskTrace()
    with mlflow.start_run(experiment_id=traced):
        for context in (
            Context("trial", tmp_path, 7, "decision", 0),
            Context("trial", tmp_path, 7, "decision", 1),
            Context("heldout", tmp_path, 7, "decision"),
        ):
            run.evaluate(task, examples(), callbacks=(callback,), context=context)
    recorded = traces(traced)
    assert len(recorded) == 3
    assert task.child.calls == ["first", "second", "third"] * 3
    assert sorted(t.info.tags["split"] for t in recorded) == ["heldout", "selection", "selection"]
    assert all(next(s for s in t.data.spans if s.parent_id is None).inputs["question"] == "first" for t in recorded)
    assert all(len([a for a in t.info.assessments if a.name == "metric"]) == 1 for t in recorded)


def test_cached_native_predictor_still_has_one_full_task_audit(traced, tmp_path, hotpot_settings, native_providers):
    settings = hotpot_settings()
    rows = load_data(settings.data_file, selection_size=2, test_size=2, seed=3).selection
    portfolio = build_comparison()
    program = portfolio.registry.build(
        portfolio.root_signature, optuna.trial.FixedTrial({"root": "all-raw-direct-none"})
    )
    task = native_providers(settings.task)
    callback = FirstTaskTrace()
    try:
        with dspy.context(lm=task, adapter=dspy.JSONAdapter()):
            with mlflow.start_run(experiment_id=traced):
                first = run.evaluate(
                    program, rows, callbacks=(callback,), context=Context("trial", tmp_path, 3, "random", 0)
                )
                requests = len(native_providers.requests)
                second = run.evaluate(
                    program, rows, callbacks=(callback,), context=Context("heldout", tmp_path, 3, "random")
                )
        assert first == second
        assert len(native_providers.requests) == requests == 2
        recorded = traces(traced)
        assert len(recorded) == 2
        assert all(any(span.name == "LM.__call__" for span in trace.data.spans) for trace in recorded)
        assert all(len([a for a in trace.info.assessments if a.name == "metric"]) == 1 for trace in recorded)
    finally:
        task.close()


@pytest.mark.parametrize("failing", ["first", "second"])
def test_task_error_propagates_and_callback_is_reusable(traced, tmp_path, failing):
    task, callback = Task(), FirstTaskTrace()
    task.child.fail_question = failing
    previous_callbacks = list(dspy.settings.callbacks)
    with mlflow.start_run(experiment_id=traced):
        with pytest.raises(ValueError, match="task failed"):
            run.evaluate(task, examples(), callbacks=(callback,), context=Context("trial", tmp_path, 7, "random", 0))
        assert dspy.settings.callbacks == previous_callbacks
        task.child.fail_question = None
        report = run.evaluate(
            task, examples(), callbacks=(callback,), context=Context("heldout", tmp_path, 7, "random")
        )
    assert report.examples == 3
    recorded = traces(traced)
    assert len(recorded) == 2
    assert all(any(a.name == "expected_answer" for a in trace.info.assessments) for trace in recorded)
    assert task.child.calls.count("first") == 2


def test_first_task_error_survives_reference_logging_failure(traced, tmp_path, monkeypatch):
    task = Task()
    task.child.fail_question = "first"

    def failed_annotation(**kwargs):
        raise OSError("annotation failed")

    monkeypatch.setattr(mlflow, "log_expectation", failed_annotation)
    with mlflow.start_run(experiment_id=traced):
        with pytest.raises(ValueError, match="task failed") as caught:
            run.evaluate(
                task, examples(), callbacks=(FirstTaskTrace(),), context=Context("trial", tmp_path, 7, "random", 0)
            )
    assert task.child.calls == ["first"]
    assert any("OSError" in note for note in caught.value.__notes__)


def test_empty_evaluation_uses_native_empty_dataset_error(traced, tmp_path):
    task = Task()
    with pytest.raises(ValueError, match="devset must"):
        run.evaluate(task, [], callbacks=(FirstTaskTrace(),), context=Context("trial", tmp_path, 7, "random", 0))
    assert task.child.calls == []


def test_missing_root_trace_fails_without_running_remaining_examples(traced, tmp_path, monkeypatch):
    task = Task()
    monkeypatch.setattr(mlflow, "get_current_active_span", lambda: None)
    with mlflow.start_run(experiment_id=traced):
        with pytest.raises(RuntimeError, match="did not observe"):
            run.evaluate(
                task, examples(), callbacks=(FirstTaskTrace(),), context=Context("trial", tmp_path, 7, "random", 0)
            )
    assert task.child.calls == ["first"]


@pytest.mark.parametrize(
    "updates", [{"disable": True}, {"log_traces": False}, {"log_traces_from_eval": True}, {"log_evals": True}]
)
def test_incompatible_native_configuration_fails_before_task(traced, tmp_path, updates):
    values = {"log_traces": True, "log_traces_from_eval": False, "log_compiles": False, "log_evals": False}
    values.update(updates)
    mlflow.dspy.autolog(**values)
    task = Task()
    with pytest.raises(ValueError, match="FirstTaskTrace requires"):
        run.evaluate(task, examples(), callbacks=(FirstTaskTrace(),), context=Context("trial", tmp_path, 7, "tpe", 0))
    assert task.child.calls == []


def test_non_evaluation_scope_is_identity_and_callback_requires_context(tmp_path):
    callback = FirstTaskTrace()

    def evaluator(*args):
        raise AssertionError("not called")

    assert callback.evaluation(Context("study", tmp_path), evaluator) is evaluator
    assert Callback().evaluation(Context("trial", tmp_path), evaluator) is evaluator
    with pytest.raises(ValueError, match="explicit stage context"):
        run.evaluate(Task(), examples(), callbacks=(callback,))


def test_explicit_runner_callback_audits_trials_and_heldout_without_changing_results(
    traced, tmp_path, hotpot_settings, native_providers
):
    settings = hotpot_settings(trials=1)
    logging = MLflowCallback(mlflow.get_tracking_uri(), "first-task-runner")
    report = run.execute(
        settings,
        callbacks=(logging, FirstTaskTrace()),
        lm_factory=native_providers,
        decision_lm_factory=native_providers,
    )
    assert report.status == "completed"
    assert len(report.runs) == 3
    assert all(r.best_score == r.heldout.answer_f1 == 100 for r in report.runs)
    experiment = mlflow.MlflowClient().get_experiment_by_name("first-task-runner").experiment_id
    recorded = traces(experiment)
    task_traces = [t for t in recorded if t.info.tags.get("trace_role") == "task"]
    assert len(task_traces) == 6
    assert sorted(t.info.tags["split"] for t in task_traces) == ["heldout"] * 3 + ["selection"] * 3
    assert all(len([a for a in t.info.assessments if a.name == "expected_answer"]) == 1 for t in task_traces)
    assert any(t.info.tags.get("trace_role") != "task" for t in recorded)
