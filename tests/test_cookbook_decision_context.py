"""Decision briefings disclose bounded selection data without evaluating programs."""

import copy
import json
from dataclasses import replace

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry
from dspy_structure.decisions import DecisionSpec
from dspy_structure.middleware import ContextEnvironment, OptunaHistoryMiddleware, StudyHistory, make_context
from dspy_structure_cookbook_decision.context import CompactHistoryMiddleware, TaskContextMiddleware


class Contract(dspy.Signature):
    """Test contract whose candidates must never be constructed by middleware."""

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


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


def environment(ids=("direct", "decomposed", "reviewed")):
    def forbidden_factory():
        raise AssertionError("Middleware must not construct any candidate")

    registry = ComponentRegistry()
    for component_id in ids:
        registry.register(Contract, forbidden_factory, id=component_id)
    snapshot = registry.snapshot()
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    frozen = study.get_trials()[-1]
    spec = DecisionSpec("root", "root", Contract, snapshot.components, None, {"active": "root"})
    context = make_context(spec, frozen, "maximize accuracy minus a logical-call penalty")
    return context, ContextEnvironment(StudyHistory(study), frozen, snapshot, spec), study, trial


def middleware(**kwargs):
    selection, provenance, model = selection_fixture()
    return TaskContextMiddleware(selection, provenance, task_model=model, **kwargs)


def test_brief_contains_real_task_rubric_objective_units_and_safe_identity_only(monkeypatch):
    context, env, study, _ = environment()
    monkeypatch.setenv("OPENAI_API_KEY", "private-environment-credential")
    before = copy.deepcopy(study.get_trials())
    result = middleware(call_penalty=0.5)(context, env)
    brief = result.extensions["task_brief"]
    assert result._core() == context._core()
    assert context.extensions == {}
    assert brief["labels"] == ["yes", "no"]
    assert brief["metric"]["name"] == "accuracy"
    assert "0 to 100" in brief["metric"]["scale"]
    assert brief["metric"]["failure_score"] == 0
    assert brief["objective"]["formula"] == "quality_percent - call_penalty * mean_logical_lm_calls"
    assert brief["objective"]["call_penalty"] == 0.5
    assert "percentage points" in brief["objective"]["penalty_units"]
    assert brief["task_model"]["huggingface_repository"] == "Qwen/Qwen2.5-3B-Instruct"
    assert brief["dataset"]["selection_count"] == 3
    assert brief["dataset"]["selection_split"] == "validation"
    assert brief["dataset"]["revision"] == "35b264d03638db9f4ce671b711558bf7ff0f80d5"
    assert len(brief["selection_demonstrations"]) == 2
    assert all(record["expected_answer"] == "yes" for record in brief["selection_demonstrations"])
    serialized = result.to_json()
    assert "held-out-passage-marker" not in serialized
    assert "held-out-gold-marker" not in serialized
    assert "private-" not in serialized
    assert study.get_trials() == before
    assert "whole configurations" in " ".join(brief["interpretation"])
    assert "zero probability" in " ".join(brief["interpretation"])


def test_demonstrations_are_bounded_and_truncation_is_explicit():
    selection, provenance, model = selection_fixture()
    selection[0].context = "p" * 1200
    selection[0].question = "q" * 600
    enrich = TaskContextMiddleware(selection, provenance, task_model=model)
    context, env, _, _ = environment()
    records = enrich(context, env).extensions["task_brief"]["selection_demonstrations"]
    assert len(records[0]["context"]) == 500
    assert len(records[0]["question"]) == 240
    assert records[0]["context_truncated"] is True and records[0]["question_truncated"] is True
    assert records[1]["context_truncated"] is False and records[1]["question_truncated"] is False
    assert len(enrich(context, env).to_json()) < 8000
    assert middleware(max_examples=0)(context, env).extensions["task_brief"]["selection_demonstrations"] == []


def test_generic_model_identity_does_not_claim_huggingface_or_expose_endpoint_credentials():
    selection, provenance, _ = selection_fixture()
    model = {
        "model": "application/model",
        "configuration_sha256": "f" * 64,
        "provider": "OpenAI API compatible; configuration identity only",
        "api_key": "private-generic-key",
        "base_url": "https://private-endpoint.example/v1",
    }
    enrich = TaskContextMiddleware(selection, provenance, task_model=model)
    context, env, _, _ = environment()
    identity = enrich(context, env).extensions["task_brief"]["task_model"]
    assert identity == {key: model[key] for key in ("model", "configuration_sha256", "provider")}
    assert "huggingface_repository" not in identity and "weights_sha256" not in identity
    assert "private-" not in json.dumps(identity)


@pytest.mark.parametrize(
    "ids,scope,calls",
    [
        (("direct", "reviewed"), "root programs", [1, 3]),
        (("supporting-quotes", "counter-evidence"), "passage-evidence components", [1, 1]),
    ],
)
def test_brief_describes_only_eligible_strategies_with_correct_cost_scope(ids, scope, calls):
    context, env, _, _ = environment(ids)
    brief = middleware()(context, env).extensions["task_brief"]
    assert brief["candidate_scope"] == scope
    assert list(brief["eligible_strategies"]) == list(ids)
    assert [record["estimated_logical_lm_calls"] for record in brief["eligible_strategies"].values()] == calls
    assert all("succeeds" in record["cost_scope"] for record in brief["eligible_strategies"].values())
    if "counter-evidence" in ids:
        assert "superficial yes" in brief["eligible_strategies"]["counter-evidence"]["mechanism"]


def test_middleware_copies_constructor_inputs_and_each_returned_brief():
    selection, provenance, model = selection_fixture()
    enrich = TaskContextMiddleware(selection, provenance, task_model=model)
    selection[0].context = "mutated passage"
    selection[0].answer = "no"
    model["ollama_tag"] = "mutated-model"
    provenance["revision"] = "f" * 40
    provenance["selection"]["example_ids"].clear()
    context, env, _, _ = environment()
    first = enrich(context, env).extensions["task_brief"]
    assert first["selection_demonstrations"][0]["context"].startswith("Selection passage")
    assert first["selection_demonstrations"][0]["expected_answer"] == "yes"
    assert first["task_model"]["ollama_tag"] == "qwen2.5:3b"
    assert first["dataset"]["revision"].startswith("35b264")
    first["task_model"]["ollama_tag"] = "another-mutation"
    first["eligible_strategies"]["direct"]["estimated_logical_lm_calls"] = 999
    second = enrich(context, env).extensions["task_brief"]
    assert second["task_model"]["ollama_tag"] == "qwen2.5:3b"
    assert second["eligible_strategies"]["direct"]["estimated_logical_lm_calls"] == 1


def test_enrichment_never_reads_environment_or_runs_models_metrics_or_factories(monkeypatch):
    context, env, _, _ = environment()

    def forbidden(*args, **kwargs):
        raise AssertionError("Task context must not run hidden work")

    monkeypatch.setattr(dspy.LM, "__call__", forbidden)
    monkeypatch.setattr(dspy.Evaluate, "__call__", forbidden)
    monkeypatch.setattr(env.study, "get_trials", forbidden)
    enriched = middleware()(context.with_extension("prior", {"safe": 1}), object())
    assert enriched.extensions["prior"] == {"safe": 1}
    assert enriched.extensions["task_brief"]["objective"]["call_penalty"] == 0


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "0.5", 10**1000])
def test_invalid_call_penalty_is_rejected_before_enrichment(value):
    with pytest.raises(ValueError, match="call_penalty"):
        middleware(call_penalty=value)


@pytest.mark.parametrize("value", [-1, 3, True, 1.5, None])
def test_demonstration_count_cannot_make_context_unbounded(value):
    with pytest.raises(ValueError, match="max_examples"):
        middleware(max_examples=value)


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
        TaskContextMiddleware(selection, provenance, task_model=model)


@pytest.mark.parametrize("ids", [(), ("unknown",), ("direct", "supporting-quotes"), ("direct", "direct")])
def test_unknown_or_mixed_candidate_families_are_not_assigned_invented_descriptions(ids):
    context, env, _, _ = environment()
    with pytest.raises(ValueError, match="known root or evidence"):
        middleware()(replace(context, candidate_ids=ids), env)


def test_compact_native_history_retains_measured_configuration_summaries_and_omits_rows():
    context, env, study, trial = environment()
    observations = {
        "quality_percent": 75.0,
        "mean_logical_lm_calls": 2.0,
        "prediction_failures": 1,
        "metric_calls": 7,
        "logical_lm_calls": 16,
        "rows": [{"example_id": "selection-private-id", "prediction": "private-raw-prediction", "score": 1}] * 20,
        "prompt_tokens_reported": 1234,
        "completion_tokens_reported": 567,
    }
    trial.suggest_categorical("root", ["decomposed"])
    trial.set_user_attr("scoring_observations", observations)
    study.tell(trial, 74.0)
    supplied = OptunaHistoryMiddleware(max_trials=4)(context.with_extension("prior", {"value": 1}), env)
    before = copy.deepcopy(supplied.extensions)
    compact = CompactHistoryMiddleware()(supplied, object())
    history = compact.extensions["optuna_history"]
    assert history["scope"] == "whole configurations"
    assert history["trials"] == [
        {
            "number": 0,
            "params": {"root": "decomposed"},
            "value": 74.0,
            "scoring_observations": {
                key: value
                for key, value in observations.items()
                if key
                not in (
                    "rows",
                    "prompt_tokens_reported",
                    "completion_tokens_reported",
                )
            },
        }
    ]
    assert supplied.extensions == before
    assert compact._core() == supplied._core()
    assert compact.extensions["prior"] == {"value": 1}
    assert "selection-private-id" not in compact.to_json()
    assert "private-raw-prediction" not in compact.to_json()
    assert len(compact.to_json()) < len(supplied.to_json())
    history["trials"][0]["params"]["root"] = "mutated"
    assert study.best_params == {"root": "decomposed"}
    assert supplied.extensions == before


def test_compact_history_preserves_absent_or_unknown_measurements_without_filling_zero():
    context, _, _, _ = environment()
    original = context.with_extension(
        "optuna_history",
        {
            "trials": [
                {"number": 0, "params": {}, "value": 25},
                {"number": 1, "params": {}, "value": None, "scoring_observations": None},
                {"number": 2, "params": {}, "value": 50, "scoring_observations": {"quality_percent": 50}},
            ]
        },
    )
    projected = CompactHistoryMiddleware()(original, object()).extensions["optuna_history"]["trials"]
    assert projected[0]["scoring_observations"] == {}
    assert projected[1]["value"] is None and projected[1]["scoring_observations"] is None
    assert projected[2]["scoring_observations"] == {"quality_percent": 50}
    assert "mean_logical_lm_calls" not in projected[2]["scoring_observations"]


def test_compact_history_is_identity_when_history_is_disabled_and_keeps_empty_native_history_empty():
    context, env, _, _ = environment()
    assert CompactHistoryMiddleware()(context, object()) is context
    empty = OptunaHistoryMiddleware()(context, env)
    assert CompactHistoryMiddleware()(empty, object()).extensions["optuna_history"]["trials"] == []


@pytest.mark.parametrize(
    "history",
    [
        None,
        {},
        {"trials": "bad"},
        {"trials": [None]},
        {
            "trials": [
                {"scoring_observations": ["bad"]},
            ]
        },
    ],
)
def test_compact_history_rejects_invalid_shapes_instead_of_inventing_evidence(history):
    context, _, _, _ = environment()
    with pytest.raises(ValueError, match="history"):
        CompactHistoryMiddleware()(context.with_extension("optuna_history", history), object())
