"""Sampler predictor construction stays separate from context and seeded sampling."""

import socket
from dataclasses import replace
from functools import partial
from typing import get_args

import dspy
import optuna
import pytest
from dspy.experimental import Choice

from dspy_structure import DecisionSampler, Registry
from dspy_structure import ensemble as ensemble_module
from dspy_structure.decision import ContractContext, DecisionEvidence
from dspy_structure.ensemble import (
    BalancedPermutations,
    EnsembleDecisionPredictor,
    EnsembleDecisionSampler,
    MeanLogProbability,
)
from tests.test_decision_ensemble import install_native_provider
from tests.test_decision_middleware import nested_registry
from tests.test_registry_build import Constant, Task
from tests.test_sampler import two_options
from tests.test_upstream_decision import provider_lm


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Predictor factory tests cannot contact a real service")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.mark.parametrize("factory", [None, 1, "dspy.Predict", object()])
def test_predictor_factory_must_be_callable_without_invoking_it_at_construction(factory):
    lm = provider_lm()
    try:
        with pytest.raises(TypeError, match="factory"):
            DecisionSampler(lm=lm, predictor_factory=factory)
    finally:
        lm.close()


def test_factory_receives_dynamic_signature_and_returns_fresh_predictors_for_nested_choices(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    created, observed = [], []

    class CustomPredict(dspy.Predict):
        pass

    def factory(signature):
        assert issubclass(signature, dspy.Signature)
        assert signature.input_fields["evidence"].annotation is DecisionEvidence
        assert get_args(signature.output_fields["selection"].annotation.model_fields["value"].annotation) == ("a", "b")
        predictor = CustomPredict(signature)
        predictor.factory_number = len(created)
        created.append(predictor)
        return predictor

    def inspect(call, context):
        assert isinstance(call.predictor, CustomPredict)
        assert call.predictor.lm is lm
        assert call.predictor.fields == {}
        observed.append((context.parameter_id, call.predictor.factory_number))
        call.predictor.fields["selection"] = {"instructions": "A per-choice prompt modification"}
        return call

    sampler = DecisionSampler(lm=lm, predictor_factory=factory, middleware=(inspect,))
    try:
        assert created == []
        program = nested_registry().build(Task, optuna.create_study(sampler=sampler).ask())
        assert program(x=2).y == 4
        assert len(requests) == len(created) == sampler.decision_calls == 2
        assert created[0] is not created[1]
        assert observed[0][0].endswith("first") and observed[1][0].endswith("second")
        assert [number for parameter, number in observed] == [0, 1]
    finally:
        lm.close()


def test_default_factory_remains_plain_native_predict_and_shared_middleware(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    seen = []

    def inspect(call, context):
        seen.append(type(call.predictor))
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(ContractContext(), inspect))
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert seen == [dspy.Predict] and len(requests) == sampler.decision_calls == 1
    finally:
        lm.close()


@pytest.mark.parametrize("defect", ["not_predict", "input", "labels", "signature", "config"])
def test_invalid_factory_outputs_fail_the_existing_action_guards_before_middleware_or_lm(monkeypatch, defect):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    visited = []

    def factory(signature):
        if defect == "not_predict":
            return object()
        predictor = dspy.Predict(signature)
        if defect == "input":
            predictor.signature = signature.with_updated_fields("evidence", type_=str)
        elif defect == "labels":
            predictor.signature = signature.with_updated_fields("selection", type_=Choice["invented"])
        elif defect == "signature":
            predictor.signature = None
        else:
            predictor.update_config(temperature=0.9)
        return predictor

    def middleware(call, context):
        visited.append(True)
        return call

    try:
        sampler = DecisionSampler(lm=lm, predictor_factory=factory, middleware=(middleware,))
        with pytest.raises((TypeError, ValueError)):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests and not visited and sampler.decision_calls == 0
    finally:
        lm.close()


def test_factory_exceptions_propagate_without_a_predictor_or_random_fallback(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    failure = RuntimeError("Explicit predictor construction failed")
    invocations = []

    def factory(signature):
        invocations.append(signature)
        raise failure

    try:
        sampler = DecisionSampler(lm=lm, predictor_factory=factory)
        assert not invocations
        with pytest.raises(RuntimeError) as caught:
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert caught.value is failure
        assert len(invocations) == 1 and not requests and sampler.decisions == {}
    finally:
        lm.close()


def test_sampler_owns_lm_binding_for_an_explicit_custom_native_predictor(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm, factory_lm = provider_lm(), provider_lm()
    created = []

    class InstrumentedPredict(dspy.Predict):
        def forward(self, **kwargs):
            assert self.lm is lm
            created.append(kwargs["evidence"].parameter_id)
            return super().forward(**kwargs)

    def factory(signature):
        predictor = InstrumentedPredict(signature)
        predictor.set_lm(factory_lm)
        return predictor

    try:
        sampler = DecisionSampler(lm=lm, predictor_factory=factory)
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert created == ["root"] and len(requests) == 1
        assert sampler.decisions[0]["root"]["selected"] == "a"
    finally:
        lm.close()
        factory_lm.close()


def test_choice_restriction_preserves_ensemble_configuration_before_a_forced_singleton(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    permutation, aggregation = BalancedPermutations(seed=19), MeanLogProbability()
    seen = []

    def inspect(call, context):
        assert isinstance(call.predictor, EnsembleDecisionPredictor)
        assert call.predictor.n == 7 and call.predictor.lm is lm
        assert call.predictor.permutation is permutation and call.predictor.aggregation is aggregation
        restricted = call.restrict_choices(("b",))
        assert type(restricted.predictor) is type(call.predictor)
        assert restricted.predictor.n == 7
        assert restricted.predictor.permutation is permutation and restricted.predictor.aggregation is aggregation
        seen.append(True)
        return restricted

    try:
        sampler = DecisionSampler(
            lm=lm,
            predictor_factory=partial(EnsembleDecisionPredictor, n=7, permutation=permutation, aggregation=aggregation),
            middleware=(inspect,),
        )
        study = optuna.create_study(sampler=sampler)
        trial = study.ask()
        assert two_options().build(Task, trial).offset == 2
        assert trial.params == {"root": "b"}
        assert seen == [True] and not requests and sampler.decision_calls == 0
    finally:
        lm.close()


def test_context_middleware_cannot_replace_the_factory_selected_predictor_type(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()

    def replace_ensemble(call, context):
        plain = dspy.Predict(call.predictor.signature)
        plain.set_lm(lm)
        return replace(call, predictor=plain)

    try:
        sampler = EnsembleDecisionSampler(lm=lm, n=3, middleware=(replace_ensemble,))
        with pytest.raises(ValueError, match="predictor"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests and sampler.decision_calls == 0
    finally:
        lm.close()


def test_context_middleware_cannot_bypass_type_ownership_by_mutating_class_in_place(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    observed = []

    class ChangedPredict(dspy.Predict):
        pass

    def change_class(call, context):
        observed.append(type(call.predictor))
        call.predictor.__class__ = ChangedPredict
        return call

    try:
        sampler = EnsembleDecisionSampler(lm=lm, n=3, middleware=(change_class,))
        with pytest.raises(ValueError, match="predictor"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert observed == [EnsembleDecisionPredictor]
        assert not requests and sampler.decision_calls == 0
    finally:
        lm.close()


def test_convenience_sampler_uses_the_same_prepared_call_bound_before_member_calls(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    try:
        sampler = EnsembleDecisionSampler(lm=lm, n=3, max_context_chars=1)
        with pytest.raises(ValueError, match="max_context_chars"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests and sampler.decision_calls == 0
    finally:
        lm.close()


def test_singletons_enqueued_choices_and_fixed_replay_do_not_construct_an_ensemble_or_infer(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    factories = []

    def factory(signature):
        factories.append(signature)
        raise AssertionError("No inference is needed for fixed choices")

    try:
        sampler = DecisionSampler(lm=lm, predictor_factory=factory)
        study = optuna.create_study(sampler=sampler)
        singleton = Registry()
        singleton.register(Task, Constant, id="only")
        singleton.adapter("only")(lambda build: Constant())
        singleton.build(Task, study.ask())
        study = optuna.create_study(sampler=sampler)
        study.enqueue_trial({"root": "b"})
        enqueued = study.ask()
        two_options().build(Task, enqueued)
        assert enqueued.params["root"] == "b"
        two_options().build(Task, optuna.trial.FixedTrial({"root": "a"}))
        assert not factories and not requests and sampler.decisions == {} and sampler.decision_calls == 0
    finally:
        lm.close()


def test_ensemble_sampler_is_a_thin_native_sampler_and_the_old_replacement_helper_is_removed():
    assert issubclass(EnsembleDecisionSampler, DecisionSampler)
    assert issubclass(EnsembleDecisionSampler, optuna.samplers.BaseSampler)
    assert EnsembleDecisionSampler.sample_independent is DecisionSampler.sample_independent
    assert not hasattr(ensemble_module, "EnsembleDecision")
