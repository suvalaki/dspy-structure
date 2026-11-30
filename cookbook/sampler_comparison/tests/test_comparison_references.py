"""Native DSPy evaluation references stay outside program inputs and call state."""

from types import SimpleNamespace

import dspy
import pytest
from comparison_test_support import rows
from dspy.utils.callback import ACTIVE_CALL_ID

from dspy_structure_cookbook_sampler_comparison.reference_callback import ReferenceAnswerCallback


class Notes(dspy.Module):
    def forward(self, context, question):
        return dspy.Prediction(notes="Countries agreed to a treaty.")


class Article(dspy.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.notes = Notes()
        self.fail = fail
        self.inputs = []

    def forward(self, context, question):
        self.inputs.append({"context": context, "question": question})
        self.notes(context=context, question=question)
        if self.fail:
            raise ValueError("offline article failure")
        return dspy.Prediction(answer="world")


@pytest.fixture
def annotations(monkeypatch):
    logged = []
    monkeypatch.setattr(
        "mlflow.get_current_active_span", lambda: SimpleNamespace(trace_id="article-trace", span_id="article-span")
    )
    monkeypatch.setattr("mlflow.log_expectation", lambda **kwargs: logged.append(kwargs))
    return logged


def evaluator(devset):
    return dspy.Evaluate(
        devset=devset,
        metric=lambda example, prediction: example.answer == prediction.answer,
        num_threads=1,
        max_errors=1,
        display_progress=False,
        display_table=False,
    )


def test_only_evaluated_article_gets_reference_without_adding_model_inputs(annotations):
    callback, program = ReferenceAnswerCallback(), Article()
    devset = rows(count=2)
    with dspy.context(callbacks=[callback]):
        result = evaluator(devset)(program)
        program(context="outside evaluation", question="not a dataset row")
    assert result.score == 100
    assert len(annotations) == 2  # The nested notes module gets no gold answer.
    assert [record["metadata"] for record in annotations] == [{"example_id": row.example_id} for row in devset]
    assert all(record["name"] == "expected_answer" and record["value"] == "world" for record in annotations)
    assert all(record["span_id"] == "article-span" and record["trace_id"] == "article-trace" for record in annotations)
    assert all(record["source"].source_type == "CODE" for record in annotations)
    assert all(record["source"].source_id == "dspy.Evaluate.devset" for record in annotations)
    assert all(set(inputs) == {"context", "question"} for inputs in program.inputs)
    assert callback._evaluations == {}


def test_devset_override_and_repeated_inputs_keep_exact_example_ids(annotations):
    callback, program = ReferenceAnswerCallback(), Article()
    override = rows("override", count=2)
    override[1].context = override[0].context
    override[1].answer = "sports"
    with dspy.context(callbacks=[callback]):
        evaluator(rows("unused"))(program, devset=override)
    assert [record["value"] for record in annotations] == ["world", "sports"]
    assert [record["metadata"]["example_id"] for record in annotations] == ["override-0", "override-1"]
    assert callback._evaluations == {}


def test_missing_example_id_does_not_invent_provenance(annotations):
    callback = ReferenceAnswerCallback()
    example = dspy.Example(context="article", question="topic?", answer="world").with_inputs("context", "question")
    with dspy.context(callbacks=[callback]):
        evaluator([example])(Article())
    assert len(annotations) == 1 and annotations[0]["metadata"] is None


def test_failed_article_still_has_reference_and_clears_evaluation_state(annotations):
    callback = ReferenceAnswerCallback()
    with dspy.context(callbacks=[callback]), pytest.raises(Exception, match="cancelled"):
        evaluator(rows())(Article(fail=True))
    assert len(annotations) == 1
    assert callback._evaluations == {}


def test_native_callback_warning_on_annotation_error_does_not_retain_rows(monkeypatch, annotations, caplog):
    callback = ReferenceAnswerCallback()

    def fail(**kwargs):
        raise OSError("offline expectation failure")

    monkeypatch.setattr("mlflow.log_expectation", fail)
    with dspy.context(callbacks=[callback]):
        assert evaluator(rows())(Article()).score == 100
    assert "offline expectation failure" in caplog.text
    assert callback._evaluations == {}


def test_absent_native_span_creates_no_reference_or_custom_span(monkeypatch, annotations):
    callback = ReferenceAnswerCallback()
    monkeypatch.setattr("mlflow.get_current_active_span", lambda: None)
    with dspy.context(callbacks=[callback]):
        evaluator(rows())(Article())
    assert annotations == [] and callback._evaluations == {}


def test_gold_in_inputs_is_not_accepted_as_an_article_reference(annotations):
    callback, program = ReferenceAnswerCallback(), Article()
    invalid = dspy.Example(context="article", question="topic?", answer="world").with_inputs(
        "context", "question", "answer"
    )
    callback.on_evaluate_start("invalid", evaluator([invalid]), {"program": program, "devset": None})
    assert callback._evaluations["invalid"].examples == {}
    callback.on_evaluate_end("invalid", None, ValueError("invalid inputs"))
    assert annotations == [] and callback._evaluations == {}


def test_missing_unknown_or_unrelated_article_call_does_not_take_another_reference(annotations):
    callback, program = ReferenceAnswerCallback(), Article()
    example = rows()[0]
    callback.on_evaluate_start("evaluation", evaluator([example]), {"program": program, "devset": None})
    token = ACTIVE_CALL_ID.set("evaluation")
    try:
        callback.on_module_start("missing", program, {"kwargs": {}})
        callback.on_module_start(
            "unknown", program, {"kwargs": {"context": "different article", "question": example.question}}
        )
        callback.on_module_start("unrelated", Article(), {"kwargs": dict(example.inputs())})
        assert annotations == []
        callback.on_module_start("article", program, {"kwargs": dict(example.inputs())})
        assert len(annotations) == 1 and annotations[0]["metadata"] == {"example_id": example.example_id}
    finally:
        ACTIVE_CALL_ID.reset(token)
        callback.on_evaluate_end("evaluation", None)
    assert callback._evaluations == {}
