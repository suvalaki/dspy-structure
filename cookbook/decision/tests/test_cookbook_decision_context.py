"""Bounded task evidence is an explicit JSON context function."""

import json

import dspy
import pytest

from dspy_structure.decision import (
    CandidateDescription,
    ContractDescription,
    DecisionCall,
    DecisionContext,
    DecisionEvidence,
    ObjectiveDescription,
)
from dspy_structure_cookbook_decision.context import TaskContext


def selection_fixture(count=3):
    selection = [
        dspy.Example(
            context=f"Selection passage {index}: the team won the match.",
            question="Did the team win?",
            answer="yes",
            example_id=f"boolq:validation:{index}",
            source_split="validation",
            constructor_payload="private-configuration-not-for-the-selector",
        ).with_inputs("context", "question")
        for index in range(count)
    ]
    provenance = {
        "task": "boolq",
        "dataset": "google/boolq",
        "revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
        "selection": {
            "source_split": "validation",
            "example_ids": [example.example_id for example in selection],
            "private_metadata": "private-selection-metadata",
        },
        "test": {"passage": "held-out-passage-marker", "gold": "held-out-gold-marker"},
        "credentials": "private-provenance-credential",
    }
    model = {
        "huggingface_repository": "Qwen/Qwen2.5-3B-Instruct",
        "ollama_tag": "qwen2.5:3b",
        "model_digest": "fixed-local-digest",
        "quantization": "Q4_K_M",
        "api_key": "private-model-credential",
        "headers": {"authorization": "private-header"},
    }
    return selection, provenance, model


def task_context(**kwargs):
    selection, provenance, model = selection_fixture()
    return TaskContext(selection, provenance, task_model=model, **kwargs)


def decision_call(ids):
    contract = ContractDescription(name="tests.BoolQ", instructions="Answer yes/no", fields=())
    candidates = tuple(CandidateDescription(id=identifier, description="Strategy") for identifier in ids)
    context = DecisionContext(
        parameter_id="root",
        contract=contract,
        candidates=candidates,
        trial_number=0,
        selections={},
        direction="maximize",
        completed_trials=(),
    )
    evidence = DecisionEvidence(
        parameter_id="root",
        contract=contract,
        candidates=candidates,
        trial_number=0,
        selections={},
        objective=ObjectiveDescription(direction="maximize"),
    )
    return DecisionCall(dspy.Predict("evidence -> selection"), evidence), context


def apply_context(enricher, ids):
    call, context = decision_call(ids)
    return enricher(call, context).evidence.model_dump(mode="json")


def test_task_context_is_bounded_copied_and_excludes_private_or_heldout_data(monkeypatch):
    selection, provenance, model = selection_fixture()
    selection[0].context = "p" * 1200
    selection[0].question = "q" * 600
    enrich = TaskContext(selection, provenance, task_model=model, call_penalty=0.5)
    call, context = decision_call(["direct", "decomposed"])
    before = call.evidence.model_dump()
    result = enrich(call, context).evidence.model_dump(mode="json")
    assert call.evidence.model_dump() == before
    brief = result["task"]
    assert brief["labels"] == ["yes", "no"]
    assert brief["objective"]["call_penalty"] == 0.5
    assert len(brief["selection_demonstrations"]) == 2
    first = brief["selection_demonstrations"][0]
    assert len(first["context"]) == 500 and first["context_truncated"]
    assert len(first["question"]) == 240 and first["question_truncated"]
    assert "held-out" not in json.dumps(result)
    assert "private-" not in json.dumps(result)
    selection[0].answer = "no"
    model["ollama_tag"] = "changed"
    result["task"]["task_model"].clear()
    assert apply_context(enrich, ["direct"])["task"]["task_model"]["ollama_tag"] == "qwen2.5:3b"
    assert apply_context(enrich, ["direct"])["task"]["selection_demonstrations"][0]["expected_answer"] == "yes"
    assert apply_context(task_context(max_examples=0), ["direct"])["task"]["selection_demonstrations"] == []


@pytest.mark.parametrize(
    "ids,scope",
    [
        (["direct", "reviewed"], "root programs"),
        (["supporting-quotes", "counter-evidence"], "passage-evidence components"),
    ],
)
def test_only_eligible_strategies_are_described(ids, scope):
    result = apply_context(task_context(), ids)["task"]
    assert result["candidate_scope"] == scope
    assert list(result["eligible_strategies"]) == ids


@pytest.mark.parametrize("ids", [[], ["unknown"], ["direct", "supporting-quotes"], ["direct", "direct"]])
def test_mixed_or_unknown_families_fail(ids):
    with pytest.raises(ValueError, match="known root or evidence"):
        apply_context(task_context(), ids)


def test_generic_identity_and_context_do_not_perform_hidden_work(monkeypatch):
    rows, provenance, _ = selection_fixture()
    model = {
        "model": "application/model",
        "configuration_sha256": "f" * 64,
        "api_key": "private-key",
        "base_url": "private-url",
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("Context must not evaluate or call models")

    monkeypatch.setattr(dspy.LM, "__call__", forbidden)
    monkeypatch.setattr(dspy.Evaluate, "__call__", forbidden)
    result = apply_context(TaskContext(rows, provenance, task_model=model), ["direct"])
    assert result["task"]["task_model"] == {"model": "application/model", "configuration_sha256": "f" * 64}


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "0.5", 10**1000])
def test_invalid_call_penalty_is_rejected_before_enrichment(value):
    with pytest.raises(ValueError, match="call_penalty"):
        task_context(call_penalty=value)


@pytest.mark.parametrize("value", [-1, 3, True, 1.5, None])
def test_demonstration_count_cannot_make_context_unbounded(value):
    with pytest.raises(ValueError, match="max_examples"):
        task_context(max_examples=value)


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        (lambda rows, provenance, model: rows.clear(), "nonempty sequence"),
        (lambda rows, provenance, model: provenance.update(task="squad"), "BoolQ selection"),
        (lambda rows, provenance, model: provenance.update(dataset="other/boolq"), "google/boolq"),
        (lambda rows, provenance, model: provenance.update(revision="main"), "pinned"),
        (lambda rows, provenance, model: provenance.pop("selection"), "selection partition"),
        (lambda rows, provenance, model: provenance["selection"].update(source_split=""), "source_split"),
        (lambda rows, provenance, model: provenance["selection"].update(example_ids=[]), "example_ids"),
        (
            lambda rows, provenance, model: provenance["selection"].update(example_ids=["same"] * len(rows)),
            "unique example_ids",
        ),
        (lambda rows, provenance, model: model.pop("huggingface_repository"), "huggingface_repository"),
        (lambda rows, provenance, model: model.update(huggingface_repository=123), "task_model"),
        (lambda rows, provenance, model: model.update(model_digest="x" * 201), "task_model"),
        (lambda rows, provenance, model: rows.__setitem__(0, {}), "native DSPy"),
        (lambda rows, provenance, model: setattr(rows[0], "source_split", "test"), "source_split"),
        (lambda rows, provenance, model: setattr(rows[0], "example_id", "heldout-id"), "example_ids/order"),
        (lambda rows, provenance, model: setattr(rows[0], "answer", "unknown"), "yes or no"),
        (lambda rows, provenance, model: setattr(rows[0], "context", ""), "nonempty strings"),
        (lambda rows, provenance, model: setattr(rows[0], "question", None), "nonempty strings"),
        (
            lambda rows, provenance, model: rows.__setitem__(0, rows[0].with_inputs("context", "question", "answer")),
            "inputs must be exactly",
        ),
    ],
)
def test_malformed_or_mixed_partition_inputs_fail_explicitly(mutation, diagnostic):
    selection, provenance, model = selection_fixture()
    mutation(selection, provenance, model)
    with pytest.raises(ValueError, match=diagnostic):
        TaskContext(selection, provenance, task_model=model)


def test_unset_example_inputs_are_rejected():
    rows, provenance, model = selection_fixture()
    rows[0] = dspy.Example(**dict(rows[0]))
    with pytest.raises(ValueError, match="inputs must be exactly"):
        TaskContext(rows, provenance, task_model=model)
