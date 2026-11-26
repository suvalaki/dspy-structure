"""Native Optuna/DSPy semantic sampling with only HTTP provider mocks."""

import json
from dataclasses import replace

import dspy
import numpy as np
import optuna
import pytest

from dspy_structure.choice import ModuleChoice
from dspy_structure.decisions import DecisionSpec
from dspy_structure.registry import ComponentRegistry
from dspy_structure.resolver import resolve
from dspy_structure.sampler import DecisionSampler, validate_probabilities
from tests.test_upstream_decision import install_provider_response, provider_lm


class Contract(dspy.Signature):
    """Return an implementation label."""

    label: str = dspy.OutputField()


class Label(dspy.Module):
    def __init__(self, label):
        super().__init__()
        self.label = label

    def forward(self):
        return dspy.Prediction(label=self.label)


def registry():
    result = ComponentRegistry()
    result.register(Contract, lambda: Label("a"), id="a")
    result.register(Contract, lambda: Label("b"), id="b")
    return result.snapshot()


def decision(snapshot, parameter="root"):
    return DecisionSpec(parameter, parameter, Contract, snapshot.components, None, {"active": []})


@pytest.mark.parametrize("route", ["jev", "generative"])
def test_native_optuna_semantic_distribution_and_diagnostics(monkeypatch, route):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 0.7})
    lm = provider_lm(route)
    sampler = DecisionSampler(lm=lm, seed=7)
    before_calls = []
    native_before = sampler.before_trial

    def record_before(study, trial):
        before_calls.append(trial.number)
        return native_before(study, trial)

    monkeypatch.setattr(sampler, "before_trial", record_before)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    sampler._bind(study, snapshot, "maximize label correctness", track_stats=True)

    def objective(trial):
        try:
            result = resolve(
                ModuleChoice(Contract),
                snapshot,
                trial,
                decision_sink=lambda spec: sampler._register(trial.number, spec),
            )
            assert result.program().label == "b"
            trial.set_user_attr("scoring_observations", {"note": "whole program"})
            return 100.0
        finally:
            trial.set_user_attr("decision_probabilities", sampler._get_diagnostics(trial.number))
            sampler._clear_trial(trial.number)

    try:
        study.optimize(objective, n_trials=2)
        assert sampler.decision_calls == 2
        assert before_calls == [0, 1]
        assert len(requests) == 2
        assert all(t.params == {"root": "b"} for t in study.trials)
        assert study.trials[0].user_attrs["decision_probabilities"]["root"] == {
            "probabilities": {"a": 0.0, "b": 1.0},
            "selected": "b",
        }
        wire = json.dumps(requests[-1][1])
        assert "whole program" in wire
        assert "optuna_history" in wire
        assert sampler._catalog == {}
    finally:
        sampler._unbind()
        lm.close()
    assert sampler._session is None


def test_seeded_weighted_draws_and_reseed(monkeypatch):
    requests = install_provider_response(monkeypatch)
    sequences = []
    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lm = provider_lm("jev")
    try:
        for _ in range(2):
            sampler = DecisionSampler(lm=lm, seed=19, history=False)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            snapshot = registry()
            sampler._bind(study, snapshot, "test")

            def objective(trial, sampler=sampler, snapshot=snapshot):
                sampler._register(trial.number, decision(snapshot))
                try:
                    trial.suggest_categorical("root", ["a", "b"])
                    return 0.0
                finally:
                    sampler._clear_trial(trial.number)

            study.optimize(objective, n_trials=150)
            sequences.append([t.params["root"] for t in study.trials])
            assert 100 < sequences[-1].count("b") < 140
            rng = sampler._weighted_rng
            sampler.reseed_rng()
            assert sampler._weighted_rng is not rng
            sampler._unbind()
        assert sequences[0] == sequences[1]
        assert len(requests) == 300
        assert "optuna_history" not in json.dumps(requests[0][1])
    finally:
        lm.close()
        optuna.logging.set_verbosity(previous_verbosity)


def test_prior_params_singleton_and_native_fallback(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm("jev")
    sampler = DecisionSampler(lm=lm)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    sampler._bind(study, snapshot, "test")

    def objective(trial):
        # Native singleton bypasses sample_independent entirely.
        sampler._register(
            trial.number, replace(decision(snapshot, "root.singleton"), candidates=snapshot.components[:1])
        )
        assert trial.suggest_categorical("root.singleton", ["a"]) == "a"
        sampler._register(trial.number, decision(snapshot, "root.next"))
        selected = trial.suggest_categorical("root.next", ["a", "b"])
        assert trial.suggest_categorical("root.next", ["a", "b"]) == selected
        trial.suggest_int("ordinary", 1, 3)
        return 0.0

    try:
        study.optimize(objective, n_trials=1)
        assert len(requests) == 1
        assert "root.singleton" in json.dumps(requests[0][1])
        frozen = study.trials[0]
        only = replace(decision(snapshot), candidates=snapshot.components[:1])
        sampler._register(frozen.number, only)
        assert (
            sampler.sample_independent(study, frozen, "root", optuna.distributions.CategoricalDistribution(["a"]))
            == "a"
        )
        assert sampler.decision_calls == 1
    finally:
        sampler._unbind()
        lm.close()


def test_bound_lifecycle_and_contract_errors(monkeypatch):
    install_provider_response(monkeypatch)
    lm = provider_lm("jev")
    sampler = DecisionSampler(lm=lm)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    other = optuna.create_study(direction="maximize")
    snapshot = registry()
    spec = decision(snapshot)
    try:
        with pytest.raises(RuntimeError, match="bound before"):
            sampler._register(0, spec)
        with pytest.raises(ValueError, match="study's sampler"):
            sampler._bind(other, snapshot, "test")
        sampler._bind(study, snapshot, "test")
        with pytest.raises(RuntimeError, match="already bound"):
            sampler._bind(study, snapshot, "test")
        trial = study.ask()
        frozen = study.get_trials()[-1]
        with pytest.raises(RuntimeError, match="Missing structural"):
            trial.suggest_categorical("root", ["a", "b"])
        sampler._register(trial.number, spec)
        sampler._register(trial.number, spec)
        with pytest.raises(ValueError, match="incompatible contract"):
            sampler._register(trial.number, replace(spec, candidates=spec.candidates[:1]))
        with pytest.raises(TypeError, match="categorical"):
            sampler.sample_independent(study, frozen, "root", optuna.distributions.FloatDistribution(0, 1))
        with pytest.raises(ValueError, match="does not match"):
            sampler.sample_independent(study, frozen, "root", optuna.distributions.CategoricalDistribution(["b", "a"]))
        with pytest.raises(RuntimeError, match="outside"):
            sampler.sample_independent(other, frozen, "root", optuna.distributions.CategoricalDistribution(["a", "b"]))
        sampler._unbind()
        sampler._unbind()
        sampler._bind(study, snapshot, "test")
    finally:
        sampler._unbind()
        lm.close()


@pytest.mark.parametrize("change", [lambda context: replace(context, candidate_ids=("evil",)), lambda context: None])
def test_middleware_cannot_alter_action_space(monkeypatch, change):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm("jev")
    sampler = DecisionSampler(lm=lm, middleware=[lambda context, environment: change(context)])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    sampler._bind(study, snapshot, "test")
    trial = study.ask()
    sampler._register(trial.number, decision(snapshot))
    try:
        with pytest.raises(ValueError, match="changed the mandatory"):
            trial.suggest_categorical("root", ["a", "b"])
        assert requests == []
    finally:
        sampler._unbind()
        lm.close()


def test_custom_enrichment_context_limit_and_failed_requests(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm("jev")

    def enrich(context, environment):
        return context.with_extension("custom", {"explicit": "annotation"})

    sampler = DecisionSampler(lm=lm, middleware=[enrich], max_context_chars=10)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    sampler._bind(study, snapshot, "test")
    trial = study.ask()
    sampler._register(trial.number, decision(snapshot))
    try:
        with pytest.raises(ValueError, match="exceeds"):
            trial.suggest_categorical("root", ["a", "b"])
        assert requests == []
        sampler.max_context_chars = 65536
        trial.suggest_categorical("root", ["a", "b"])
        assert "annotation" in json.dumps(requests[-1][1])
    finally:
        sampler._unbind()
        lm.close()


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        {},
        {"a": 1},
        {"a": 1, "b": 0, "extra": 0},
        {"a": 0, "b": 0},
        {"a": -1, "b": 2},
        {"a": float("nan"), "b": 1},
        {"a": float("inf"), "b": 1},
        {"a": True, "b": 1},
        {"a": "0.5", "b": 0.5},
        {"a": 1e308, "b": 1e308},
    ],
)
def test_invalid_probability_evidence(evidence):
    with pytest.raises(ValueError, match="probabilit"):
        validate_probabilities(evidence, ("a", "b"))


def test_probability_order_and_normalization():
    assert np.allclose(validate_probabilities({"b": 0.3, "a": 0.1}, ("a", "b")), [0.25, 0.75])


def test_invalid_constructor():
    with pytest.raises(TypeError, match=r"native dspy\.LM"):
        DecisionSampler(lm=object())
    lm = provider_lm("jev")
    try:
        for limit in [0, -1, True, 2.5]:
            with pytest.raises(ValueError, match="positive integer"):
                DecisionSampler(lm=lm, max_context_chars=limit)
    finally:
        lm.close()


@pytest.mark.parametrize(
    ("evidence", "error"),
    [
        ({"a": 0, "b": 0}, ValueError),
        ({"a": -0.2, "b": 1.2}, dspy.utils.exceptions.LMProviderError),
        ({"a": float("nan"), "b": 0.5}, dspy.utils.exceptions.LMProviderError),
        ({"a": 0.5, "wrong": 0.5}, dspy.utils.exceptions.LMProviderError),
    ],
)
def test_malformed_real_jev_provider_evidence_fails_without_fallback(monkeypatch, evidence, error):
    requests = install_provider_response(monkeypatch, evidence)
    lm = provider_lm("jev")
    sampler = DecisionSampler(lm=lm)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    sampler._bind(study, snapshot, "test")
    trial = study.ask()
    sampler._register(trial.number, decision(snapshot))
    try:
        with pytest.raises(error):
            trial.suggest_categorical("root", ["a", "b"])
        assert len(requests) == 1
        assert trial.params == {}
        assert sampler.decision_calls == 1
    finally:
        sampler._unbind()
        lm.close()


def test_production_selector_preserves_task_model_and_adapter(monkeypatch):
    install_provider_response(monkeypatch)
    lm = provider_lm("generative")
    task_lm = provider_lm("jev")
    task_adapter = dspy.ChatAdapter()
    sampler = DecisionSampler(lm=lm)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    sampler._bind(study, snapshot, "test")
    trial = study.ask()
    sampler._register(trial.number, decision(snapshot))
    try:
        with dspy.context(lm=task_lm, adapter=task_adapter):
            trial.suggest_categorical("root", ["a", "b"])
            assert dspy.settings.lm is task_lm
            assert dspy.settings.adapter is task_adapter
        assert task_lm.history == []
    finally:
        sampler._unbind()
        lm.close()
        task_lm.close()
