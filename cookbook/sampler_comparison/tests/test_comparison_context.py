"""Core middleware composition and bounded selection-only cookbook evidence."""

import json

import dspy
import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from pydantic import ValidationError

from dspy_structure_cookbook_ag_news.comparison import build_comparison, implementation_details
from dspy_structure_cookbook_ag_news.data import metric
from dspy_structure_cookbook_sampler_comparison import context, experiment, run
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings, EvidenceSettings


def test_explicit_default_composition_is_recorded_in_inspectable_plan(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection cannot inspect source or call models")

    monkeypatch.setattr("inspect.getsource", forbidden)
    monkeypatch.setattr(dspy.LM, "__call__", forbidden)
    configured = ComparisonSettings(evidence=EvidenceSettings(examples=2, observations=True, code=True))
    plan = run.make_plan(configured)
    assert plan.middleware == (
        "ContractContext",
        "ObjectiveContext",
        "TaskContext",
        "ImplementationContext",
        "TrialHistory",
        "ContractExamples",
        "TrialObservations",
        "ImplementationCode",
    )
    assert plan.evidence.examples == 2 and plan.evidence.observations and plan.evidence.code
    assert "api_key" not in plan.model_dump_json()


def test_authored_prompt_variants_are_fresh_explicit_data_and_preserve_portfolio():
    first = implementation_details()
    first["direct-main-event"]["bound_prompt"] = "caller mutation"
    second = implementation_details()
    assert second["direct-main-event"]["bound_prompt"] != "caller mutation"
    assert second["direct-main-event"]["bound_prompt"] != second["direct-headline-lead"]["bound_prompt"]
    assert set(second) == {candidate.id for candidate in build_comparison().registry.components}
    assert len(build_comparison().configurations) == 39


def test_full_context_uses_core_middleware_and_existing_selection_metric_calls(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    # This deliberately custom metric supplies failures so the already executed
    # selection results yield mistake examples. There is no extra evaluation.
    monkeypatch.setattr(experiment, "accuracy", lambda example, prediction: 0.0)
    configured = settings(
        target_percent=None,
        trials=2,
        evidence=EvidenceSettings(examples=1, observations=True, error_examples=1, code=True),
    )
    report = experiment.run_one(
        configured, "decision", 7, 0, rows(), rows("heldout"), lm_factory=provider, decision_lm_factory=provider
    )
    assert report.attempts == 2 and report.heldout.score == 0
    roots = [evidence for evidence in provider.contexts if evidence["parameter_id"] == "root"]
    assert len(roots) == 2
    first, second = roots
    assert first["objective"] == {
        "direction": "maximize",
        "metric": "accuracy",
        "scale": [0.0, 100.0],
        "description": "Percentage of selection articles classified into their correct AG News category.",
    }
    assert first["task"]["labels"] == ["world", "sports", "business", "science_technology"]
    assert first["examples"][0]["outputs"] == {"answer": "world"}
    assert first["observations"] == {} and first["history"] == []
    observed = second["observations"]["0"]
    assert observed["per_label_accuracy"]["world"] == {"count": 1, "accuracy_percent": 0.0}
    assert observed["mistakes"][0]["expected_answer"] == "world"
    assert observed["mistakes"][0]["partition"] == "selection"
    assert "DirectRoot" in json.dumps(first["implementations"])
    assert "bound_prompt" in json.dumps(provider.contexts[1]["implementations"])
    assert "HELDOUT_PASSAGE" not in json.dumps(provider.contexts)
    assert len([request for request in provider.requests if not request["semantic"]]) == 3


def test_default_context_contains_no_article_examples_or_recorded_error_labels(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    configured = settings(target_percent=None, trials=2)
    experiment.run_one(
        configured, "decision", 7, 0, rows(), rows("heldout"), lm_factory=provider, decision_lm_factory=provider
    )
    assert all(evidence["examples"] == [] and evidence["observations"] == {} for evidence in provider.contexts)
    assert "SELECTION_PASSAGE" not in json.dumps(provider.contexts)
    assert "expected_answer" not in json.dumps(provider.contexts)


def test_observation_and_examples_options_are_independent_and_bounds_are_explicit():
    configured = settings(history=0, evidence=EvidenceSettings(error_examples=2))
    assert context.middleware_names(configured)[-1] == "TrialObservations"
    stages = context.make_middleware(configured, build_comparison(), rows())
    assert type(stages[-1]).__name__ == "TrialObservations"
    collector = context.SelectionObservations(error_examples=1)
    article = rows()[0]
    collector.observe(article, dspy.Prediction(answer="other category"), 0)
    collector.observe(article, dspy.Prediction(answer="business"), 0)
    result = collector.result()
    assert result["confusion_counts"]["world"] == {"invalid": 1, "business": 1}
    assert result["per_label_accuracy"]["sports"] == {"count": 0, "accuracy_percent": None}
    assert len(result["mistakes"]) == 1
    aggregate = context.SelectionObservations(error_examples=0)
    aggregate.observe(article, dspy.Prediction(answer="world"), 1)
    assert "mistakes" not in aggregate.result()


@pytest.mark.parametrize(
    "answer",
    ['"Business."', "  BUSINESS  ", "\t'BuSiNeSs!'\n", "\n business \t"],
)
def test_observation_categories_use_the_exact_metric_normalization(answer):
    article = rows()[0]
    article.answer = "business"
    prediction = dspy.Prediction(answer=answer)
    score = metric(article, prediction)
    assert score == 1.0
    collector = context.SelectionObservations(error_examples=1)
    collector.observe(article, prediction, score)
    result = collector.result()
    assert result["confusion_counts"]["business"] == {"business": 1}
    assert result["per_label_accuracy"]["business"] == {"count": 1, "accuracy_percent": 100.0}
    assert result["mistakes"] == []


def test_nontext_predictions_remain_invalid_for_both_metric_and_observations():
    article = rows()[0]
    prediction = dspy.Prediction(answer=None)
    score = metric(article, prediction)
    assert score == 0.0
    collector = context.SelectionObservations(error_examples=1)
    collector.observe(article, prediction, score)
    result = collector.result()
    assert result["confusion_counts"]["world"] == {"invalid": 1}
    assert result["mistakes"][0]["prediction"] == ""


@pytest.mark.parametrize("values", [{"examples": 5}, {"examples": True}, {"error_examples": -1}, {"code_chars": 0}])
def test_invalid_evidence_settings_fail_before_any_preparation(values):
    with pytest.raises(ValidationError):
        EvidenceSettings(**values)
