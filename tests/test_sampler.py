"""Native DSPy probability evidence drives only registered Optuna choices."""

import json
from dataclasses import replace

import dspy
import optuna
import pytest

from dspy_structure import DecisionSampler, Registry
from dspy_structure.decision import ContractContext, ObjectiveContext, TrialHistory, TrialObservations
from dspy_structure.sampler import _probabilities
from tests.test_registry_build import Constant, Task
from tests.test_upstream_decision import chat_lm, install_provider_response, provider_lm


def two_options():
    registry = Registry()
    registry.register(Task, Constant, id="a", description="First option")
    registry.register(Task, Constant, id="b", description="Second option")
    registry.adapter("a")(lambda build, **kwargs: Constant(offset=1, **kwargs))
    registry.adapter("b")(lambda build, **kwargs: Constant(offset=2, **kwargs))
    return registry


def test_native_decision_probabilities_select_and_preserve_task_lm(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 1.0})
    lm = provider_lm()
    task_lm = chat_lm()
    sampler = DecisionSampler(lm=lm, seed=4)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    registry = two_options()
    trial = study.ask()
    try:
        with dspy.context(lm=task_lm, adapter=dspy.ChatAdapter()):
            program = registry.build(Task, trial)
            assert dspy.settings.lm is task_lm
            assert isinstance(dspy.settings.adapter, dspy.ChatAdapter)
        assert program.offset == 2
        assert trial.params == {"root": "b"}
        assert sampler.decisions[trial.number]["root"] == {
            "probabilities": {"a": 0.0, "b": 1.0},
            "selected": "b",
        }
        assert len(requests) == 1
        request = json.dumps(requests[0][1])
        assert "First option" in request
        assert "Second option" in request
        assert "Transform an integer" in request
        assert requests[0][0].endswith("/v1/systemone")
    finally:
        lm.close()
        task_lm.close()


def test_singleton_and_unrelated_native_suggestions_do_not_call_selector(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm, seed=5)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        trial = study.ask()
        assert trial.suggest_float("ordinary_float", 0.0, 1.0) >= 0.0
        assert trial.suggest_categorical("ordinary_category", ["a", "b"]) in {"a", "b"}
        registry = Registry()
        registry.register(Task, Constant, id="single")
        registry.adapter("single")(lambda build: Constant(offset=3))
        assert registry.build(Task, trial).offset == 3
        assert requests == []
        assert "root" in trial.user_attrs["construction"]
        assert not sampler.decisions.get(trial.number)
    finally:
        lm.close()


def test_completed_native_history_and_observations_reach_context_without_builder_payloads(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    seen = []

    def context(call, state):
        seen.append(call.evidence.model_dump(mode="json"))
        return replace(
            call,
            evidence=call.evidence.model_copy(
                update={
                    "additional": {"task_note": "application-supplied objective"},
                }
            ),
        )

    lm = provider_lm()
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                ContractContext(),
                ObjectiveContext(),
                TrialHistory(recent=1),
                TrialObservations(keys=("signal",)),
                context,
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=0.1, user_attrs={"observations": {"old": "excluded-row"}}))
        study.add_trial(optuna.trial.create_trial(value=0.9, user_attrs={"observations": {"signal": "empirical-row"}}))
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState.FAIL, user_attrs={"observations": {"failure": "excluded-failure"}}
            )
        )
        registry = two_options()
        trial = study.ask()
        program = registry.build(Task, trial, resource="private-builder-payload")
        assert program.resource == "private-builder-payload"
        rendered = json.dumps(seen[0])
        assert "empirical-row" in rendered
        assert "excluded-row" not in rendered
        assert "excluded-failure" not in rendered
        assert "private-builder-payload" not in rendered
        assert "application-supplied objective" in json.dumps(requests[0][1])
        trial.set_user_attr("probabilities", sampler.decisions.pop(trial.number))
        study.tell(trial, 1.0)
        assert study.best_trial.user_attrs["probabilities"]["root"]["selected"] == "a"
    finally:
        lm.close()


def test_zero_history_is_an_explicit_ablation(monkeypatch):
    install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    seen = []
    lm = provider_lm()
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                TrialHistory(recent=0),
                lambda call, state: (seen.append(call.evidence.model_dump(mode="json")), call)[1],
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=1.0, user_attrs={"observations": {"hidden": "history-row"}}))
        two_options().build(Task, study.ask())
        assert "history-row" not in json.dumps(seen)
    finally:
        lm.close()


@pytest.mark.parametrize(
    "options",
    [
        {"middleware": 3},
        {"middleware": (None,)},
        {"middleware": "not a middleware sequence"},
        {"max_context_chars": 0},
        {"max_context_chars": True},
        {"max_context_chars": 2.5},
    ],
)
def test_sampler_rejects_invalid_configuration(options):
    lm = provider_lm()
    try:
        with pytest.raises((TypeError, ValueError)):
            DecisionSampler(lm=lm, **options)
    finally:
        lm.close()


@pytest.mark.parametrize("lm", [None, object(), "openai/model"])
def test_sampler_requires_a_native_lm(lm):
    with pytest.raises(TypeError):
        DecisionSampler(lm=lm)


def test_sampler_rejects_an_ordinary_chat_client_before_any_request(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = chat_lm()
    try:
        assert lm.supports_decision_requests is False
        with pytest.raises(TypeError, match="must support native decision requests"):
            DecisionSampler(lm=lm)
        assert requests == []
    finally:
        lm.close()


def test_invalid_native_evidence_fails_without_a_chat_fallback(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 0.0})
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        with pytest.raises(ValueError):
            two_options().build(Task, study.ask())
        assert len(requests) == 1
        assert requests[0][0].endswith("/v1/systemone")
        assert sampler.decisions == {}
    finally:
        lm.close()


@pytest.mark.parametrize("capability", [False, None, 1, "true"])
def test_sampler_requires_an_explicit_true_decision_capability(monkeypatch, capability):
    requests = install_provider_response(monkeypatch)
    lm = chat_lm()
    monkeypatch.setattr(type(lm), "supports_decision_requests", capability)
    try:
        with pytest.raises(TypeError, match="must support native decision requests"):
            DecisionSampler(lm=lm)
        assert requests == []
    finally:
        lm.close()


@pytest.mark.parametrize(
    "transform",
    [
        lambda call, state: None,
        lambda call, state: replace(
            call, evidence=call.evidence.model_copy(update={"additional": {"extra": object()}})
        ),
        lambda call, state: replace(
            call, evidence=call.evidence.model_copy(update={"additional": {"extra": float("nan")}})
        ),
    ],
)
def test_context_must_remain_serializable_json(monkeypatch, transform):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm, middleware=(transform,))
        with pytest.raises((TypeError, ValueError)):
            two_options().build(Task, optuna.create_study(direction="maximize", sampler=sampler).ask())
        assert requests == []
    finally:
        lm.close()


def test_context_cannot_replace_the_canonical_choice_set(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:

        def change_domain(call, state):
            return replace(call, evidence=call.evidence.model_copy(update={"candidates": ()}))

        sampler = DecisionSampler(lm=lm, middleware=(change_domain,))
        with pytest.raises(ValueError):
            two_options().build(Task, optuna.create_study(direction="maximize", sampler=sampler).ask())
        assert requests == []
    finally:
        lm.close()


def test_context_size_limit_rejects_before_model_request(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm, max_context_chars=10)
        with pytest.raises(ValueError):
            two_options().build(Task, optuna.create_study(direction="maximize", sampler=sampler).ask())
        assert requests == []
    finally:
        lm.close()


def test_probability_draw_seed_reproduces_identical_evidence(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.2, "b": 0.8})
    lm = provider_lm()
    try:
        selections = []
        for _ in range(2):
            sampler = DecisionSampler(lm=lm, seed=81)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            registry = two_options()
            current = []
            for _ in range(24):
                trial = study.ask()
                registry.build(Task, trial)
                current.append(trial.params["root"])
                study.tell(trial, 1.0)
            selections.append(current)
        assert selections[0] == selections[1]
        assert set(selections[0]) == {"a", "b"}
        assert selections[0].count("b") > selections[0].count("a")
        assert len(requests) == 48
    finally:
        lm.close()


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        [0.2, 0.8],
        {"a": 1.0},
        {"a": 0.2, "b": 0.8, "c": 0.0},
        {"a": True, "b": 1.0},
        {"a": "0.2", "b": 0.8},
        {"a": float("nan"), "b": 1.0},
        {"a": float("inf"), "b": 1.0},
        {"a": -0.1, "b": 1.1},
        {"a": 0.0, "b": 0.0},
        {"a": 1e308, "b": 1e308},
    ],
)
def test_probability_evidence_rejects_invalid_labels_values_and_mass(evidence):
    with pytest.raises(ValueError):
        _probabilities(evidence, ("a", "b"))


def test_probability_evidence_normalizes_positive_mass():
    assert _probabilities({"a": 2, "b": 8.0}, ("a", "b")).tolist() == pytest.approx([0.2, 0.8])


def test_structural_metadata_requires_the_same_native_categorical_domain(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.enqueue_trial({"root": "a"})
        initial = study.ask()
        two_options().build(Task, initial)
        metadata = initial.user_attrs["construction"]
        study.tell(initial, 1.0)
        continuous = study.ask()
        continuous.set_user_attr("construction", metadata)
        with pytest.raises(TypeError, match="categorical"):
            continuous.suggest_float("root", 0.0, 1.0)
        changed = study.ask()
        changed.set_user_attr("construction", metadata)
        with pytest.raises(ValueError, match="domain"):
            changed.suggest_categorical("root", ["a", "different"])
        assert requests == []
    finally:
        lm.close()


def test_native_sampler_hook_handles_singleton_and_reseeding(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm)
        sampler.reseed_rng()
        study = optuna.create_study(direction="maximize", sampler=sampler)
        trial = optuna.trial.create_trial(
            value=1.0,
            user_attrs={"construction": {"single": {"candidate_ids": ["only"]}}},
        )
        assert (
            sampler.sample_independent(study, trial, "single", optuna.distributions.CategoricalDistribution(["only"]))
            == "only"
        )
        assert requests == []
        assert sampler.decision_calls == 0
    finally:
        lm.close()


def test_history_includes_older_best_alongside_the_recent_window(monkeypatch):
    install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    seen = []
    lm = provider_lm()
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                TrialHistory(recent=1),
                lambda call, state: (seen.append(call.evidence.model_dump(mode="json")), call)[1],
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=1.0, user_attrs={"observations": {"label": "older-best"}}))
        study.add_trial(optuna.trial.create_trial(value=0.2, user_attrs={"observations": {"label": "recent"}}))
        two_options().build(Task, study.ask())
        assert [entry["number"] for entry in seen[0]["history"]] == [0, 1]
    finally:
        lm.close()
