"""Decision-only no-repeat choices keep native Optuna distributions stable."""

import json
from dataclasses import replace

import optuna
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse
from dspy.experimental import Choice

from dspy_structure import DecisionSampler, Registry, TypedModule
from dspy_structure.decision import (
    ArchitectureContext,
    ChoicesExhaustedError,
    ContractContext,
    ExcludeEvaluated,
    ImplementationCode,
    ObjectiveContext,
    TrialHistory,
)
from tests.test_registry_build import AffineStep, Step, Task, populated_registry
from tests.test_upstream_decision import provider_lm


class ArchitectureRoot(TypedModule[Task]):
    """Execute an explicitly replayed nested program without runtime selection."""

    def __init__(self, program):
        super().__init__()
        self.program = program

    def forward(self, x):
        return self.program(x=x)


def architecture_registry():
    """Register whole-architecture choices using the existing builder alone."""
    inner = populated_registry()
    inner.register(Step, AffineStep, id="affine")
    inner.adapter("affine")(lambda build, *, amount: AffineStep(multiplier=amount, bias=0))
    configurations = {
        "a": {"root": "direct"},
        "b": {"root": "pipeline", "root::pipeline.a:first": "increment", "root::pipeline.a:second": "increment"},
        "c": {"root": "pipeline", "root::pipeline.a:first": "increment", "root::pipeline.a:second": "affine"},
    }
    outer = Registry()
    for identifier, parameters in configurations.items():
        outer.register(Task, ArchitectureRoot, id=identifier, description=f"Complete architecture {identifier}")
        outer.adapter(identifier)(
            lambda build, parameters=dict(parameters): ArchitectureRoot(
                inner.build(Task, optuna.trial.FixedTrial(dict(parameters)), offset=1)
            )
        )
    return outer, configurations


def install_remaining_choice_provider(monkeypatch):
    """Return a native distribution over exactly the requested remaining IDs."""
    requests = []

    def stream(self, request):
        assert request.url == "http://127.0.0.1:11434/v1/systemone"
        body = json.loads(request.body)
        requests.append(body)
        choices = tuple(body["questions"]["selection"]["criteria"])
        probabilities = {identifier: float(index == 0) for index, identifier in enumerate(choices)}
        response = {
            "model": body["model"],
            "answers": {
                "selection": {
                    "type": "choice",
                    "choice": choices[0],
                    "confidence": 1.0,
                    "probabilities": probabilities,
                }
            },
        }
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(response).encode()]),
            release=lambda consumed: None,
        )

    monkeypatch.setattr(StdlibTransport, "stream", stream)
    return requests


def test_default_exclusion_shrinks_native_choices_but_keeps_the_optuna_domain(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    try:
        sampler = DecisionSampler(lm=lm, seed=7)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        for value in (1.0, 2.0, 3.0):
            trial = study.ask()
            registry.build(Task, trial)
            study.tell(trial, value)
        assert [trial.params["root"] for trial in study.trials] == ["a", "b", "c"]
        assert [tuple(body["questions"]["selection"]["criteria"]) for body in requests] == [
            ("a", "b", "c"),
            ("b", "c"),
        ]
        assert sampler.decision_calls == 2
        assert all(trial.distributions["root"].choices == ("a", "b", "c") for trial in study.trials)
        assert [trial.value for trial in study.trials] == [1, 2, 3]
    finally:
        lm.close()


def test_exhaustion_is_explicit_without_another_model_call_or_materialization(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    try:
        sampler = DecisionSampler(lm=lm)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        for value in (1.0, 2.0, 3.0):
            trial = study.ask()
            registry.build(Task, trial)
            study.tell(trial, value)
        extra = study.ask()
        with pytest.raises(ChoicesExhaustedError):
            registry.build(Task, extra)
        assert extra.params == {}
        assert len(requests) == sampler.decision_calls == 2
        assert [(trial.params["root"], trial.value) for trial in study.trials[:3]] == [
            ("a", 1),
            ("b", 2),
            ("c", 3),
        ]
    finally:
        lm.close()


def test_full_architecture_maps_and_history_remain_available_after_exclusion(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, configurations = architecture_registry()
    seen = []

    def record(call, context):
        seen.append(call.evidence.model_dump(mode="json"))
        return call

    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                ArchitectureContext(configurations),
                ContractContext(),
                ObjectiveContext(),
                TrialHistory(recent=20),
                ExcludeEvaluated(),
                ImplementationCode(registry=registry),
                record,
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        outputs = []
        for score in (61.0, 68.0, 70.0):
            trial = study.ask()
            program = registry.build(Task, trial)
            outputs.append(program(x=2).y)
            study.tell(trial, score)
        assert outputs == [3, 5, 6]
        assert all(evidence["architectures"] == configurations for evidence in seen)
        assert [row["value"] for row in seen[-1]["history"]] == [61, 68]
        assert seen[-1]["history"][0]["params"] == {"root": "a"}
        assert all("class ArchitectureRoot" in json.dumps(evidence["sources"]) for evidence in seen)
        assert all(len(evidence["sources"]) == 1 for evidence in seen)
        assert all("candidates" not in evidence for evidence in seen)
        assert requests[0]["state"]["inputs"]["evidence"]["architectures"] == configurations
        assert set(requests[1]["questions"]["selection"]["criteria"]) == {"b", "c"}
    finally:
        lm.close()


def test_exclusion_uses_all_completed_trials_beyond_the_prompt_history_window(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    try:
        sampler = DecisionSampler(lm=lm, middleware=(TrialHistory(recent=1, include_best=False), ExcludeEvaluated()))
        study = optuna.create_study(direction="maximize", sampler=sampler)
        distribution = optuna.distributions.CategoricalDistribution(("a", "b", "c"))
        study.add_trial(
            optuna.trial.create_trial(params={"root": "a"}, distributions={"root": distribution}, value=0.1)
        )
        for value in range(1, 8):
            study.add_trial(optuna.trial.create_trial(value=float(value)))
        registry.build(Task, study.ask())
        assert tuple(requests[0]["questions"]["selection"]["criteria"]) == ("b", "c")
        evidence = requests[0]["state"]["inputs"]["evidence"]
        assert [row["number"] for row in evidence["history"]] == [7]
        assert evidence["history"][0]["params"] == {}
    finally:
        lm.close()


def test_exclusion_is_restored_from_native_study_storage(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    storage = optuna.storages.InMemoryStorage()
    try:
        first = optuna.create_study(study_name="architecture-resume", storage=storage, sampler=DecisionSampler(lm=lm))
        trial = first.ask()
        registry.build(Task, trial)
        first.tell(trial, 0.5)
        resumed = optuna.load_study(study_name="architecture-resume", storage=storage, sampler=DecisionSampler(lm=lm))
        next_trial = resumed.ask()
        registry.build(Task, next_trial)
        assert next_trial.params == {"root": "b"}
        assert tuple(requests[-1]["questions"]["selection"]["criteria"]) == ("b", "c")
        assert resumed.trials[0].value == 0.5
    finally:
        lm.close()


def test_default_history_retains_all_architecture_scores_beyond_twenty(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    try:
        study = optuna.create_study(direction="maximize", sampler=DecisionSampler(lm=lm))
        distribution = optuna.distributions.CategoricalDistribution(("a", "b", "c"))
        study.add_trial(
            optuna.trial.create_trial(params={"root": "a"}, distributions={"root": distribution}, value=0.1)
        )
        for value in range(1, 31):
            study.add_trial(optuna.trial.create_trial(value=float(value)))
        registry.build(Task, study.ask())
        assert tuple(requests[0]["questions"]["selection"]["criteria"]) == ("b", "c")
        history = requests[0]["state"]["inputs"]["evidence"]["history"]
        assert len(history) == 31
        assert [row["number"] for row in history] == list(range(31))
        assert [row["value"] for row in history] == [0.1, *range(1, 31)]
    finally:
        lm.close()


@pytest.mark.parametrize("state", [optuna.trial.TrialState.FAIL, optuna.trial.TrialState.PRUNED])
def test_failed_or_pruned_attempts_are_not_successful_evaluations(monkeypatch, state):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    try:
        study = optuna.create_study(sampler=DecisionSampler(lm=lm))
        distribution = optuna.distributions.CategoricalDistribution(("a", "b", "c"))
        study.add_trial(
            optuna.trial.create_trial(params={"root": "a"}, distributions={"root": distribution}, state=state)
        )
        trial = study.ask()
        registry.build(Task, trial)
        assert tuple(requests[0]["questions"]["selection"]["criteria"]) == ("a", "b", "c")
        assert trial.params["root"] == "a"
    finally:
        lm.close()


@pytest.mark.parametrize("choices", [("a", "b", "c"), ("b", "a"), ("a", "invented"), ("a", "a"), ("a", 2)])
def test_later_middleware_cannot_reintroduce_expand_or_reorder_choices(monkeypatch, choices):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()

    def narrow(call, context):
        return call.restrict_choices(("a", "b"))

    def change(call, context):
        return call.restrict_choices(choices)

    try:
        sampler = DecisionSampler(lm=lm, middleware=(narrow, change))
        with pytest.raises(ValueError):
            registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


def test_reintroducing_an_evaluated_choice_is_rejected_before_inference(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()

    def reintroduce(call, context):
        return call.restrict_choices(("a", "b", "c"))

    try:
        sampler = DecisionSampler(lm=lm, middleware=(ExcludeEvaluated(), reintroduce))
        study = optuna.create_study(sampler=sampler)
        distribution = optuna.distributions.CategoricalDistribution(("a", "b", "c"))
        study.add_trial(
            optuna.trial.create_trial(params={"root": "a"}, distributions={"root": distribution}, value=0.5)
        )
        with pytest.raises(ValueError):
            registry.build(Task, study.ask())
        assert not requests
    finally:
        lm.close()


def test_an_explicit_empty_choice_set_is_exhausted_not_a_random_fallback(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()
    try:
        sampler = DecisionSampler(lm=lm, middleware=(lambda call, context: call.restrict_choices(()),))
        with pytest.raises(ChoicesExhaustedError):
            registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
        assert sampler.decisions == {}
    finally:
        lm.close()


def test_direct_predictor_edits_cannot_bypass_monotone_exclusion(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()

    def restore_all(call, context):
        original = Choice[tuple((candidate.id, candidate.description) for candidate in context.candidates)]
        call.predictor.signature = call.predictor.signature.with_updated_fields("selection", type_=original)
        call.predictor.set_criteria(
            "selection", {candidate.id: candidate.description for candidate in context.candidates}
        )
        return replace(call, candidates=context.candidates)

    try:
        sampler = DecisionSampler(lm=lm, middleware=(ExcludeEvaluated(), restore_all))
        study = optuna.create_study(sampler=sampler)
        distribution = optuna.distributions.CategoricalDistribution(("a", "b", "c"))
        study.add_trial(
            optuna.trial.create_trial(params={"root": "a"}, distributions={"root": distribution}, value=0.5)
        )
        with pytest.raises(ValueError, match="decision contract"):
            registry.build(Task, study.ask())
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


def test_public_choice_restriction_requires_a_native_signature(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()

    def invalid_signature(call, context):
        call.predictor.signature = None
        return call.restrict_choices(("a", "b"))

    try:
        sampler = DecisionSampler(lm=lm, middleware=(invalid_signature,))
        with pytest.raises(TypeError, match="native DSPy Signature"):
            registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize("allowed", [("a", "b", "c"), ("a", "b")])
def test_restricting_to_the_current_ordered_choices_preserves_native_requests(monkeypatch, allowed):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()

    def initial(call, context):
        return call.restrict_choices(allowed)

    def no_op(call, context):
        return call.restrict_choices(tuple(candidate.id for candidate in call.candidates))

    try:
        sampler = DecisionSampler(lm=lm, middleware=(ContractContext(), initial, no_op))
        study = optuna.create_study(sampler=sampler)
        for _ in range(2):
            trial = study.ask()
            registry.build(Task, trial)
            study.tell(trial, 1)
        assert [tuple(body["questions"]["selection"]["criteria"]) for body in requests] == [allowed, allowed]
        assert all(trial.distributions["root"].choices == ("a", "b", "c") for trial in study.trials)
    finally:
        lm.close()


@pytest.mark.parametrize("sampler", [optuna.samplers.RandomSampler(seed=3), optuna.samplers.TPESampler(seed=3)])
def test_random_and_tpe_keep_native_repeat_behavior_and_full_domains(sampler):
    registry, _ = architecture_registry()
    study = optuna.create_study(sampler=sampler)
    study.optimize(lambda trial: float(registry.build(Task, trial)(x=2).y), n_trials=8)
    assert len(study.trials) == 8
    assert len({trial.params["root"] for trial in study.trials}) < len(study.trials)
    assert all(trial.distributions["root"].choices == ("a", "b", "c") for trial in study.trials)


def test_architecture_context_copies_the_explicit_static_catalog(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, configurations = architecture_registry()
    original = {identifier: dict(params) for identifier, params in configurations.items()}
    context = ArchitectureContext(configurations)
    configurations["a"]["root"] = "mutated after preparation"
    try:
        sampler = DecisionSampler(lm=lm, middleware=(context,))
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert requests[0]["state"]["inputs"]["evidence"]["architectures"] == original
    finally:
        lm.close()


@pytest.mark.parametrize("catalog_first", [False, True])
def test_shared_architecture_catalog_retains_authored_descriptions_once_in_either_stage_order(
    monkeypatch, catalog_first
):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, configurations = architecture_registry()
    catalog = ArchitectureContext(configurations)
    descriptions = ContractContext()
    stages = (catalog, descriptions) if catalog_first else (descriptions, catalog)
    try:
        sampler = DecisionSampler(lm=lm, middleware=stages)
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        body = requests[0]
        assert body["state"]["inputs"]["evidence"]["architectures"] == configurations
        assert body["questions"]["selection"]["criteria"] == {
            identifier: "Complete architecture " + identifier for identifier in configurations
        }
        assert "candidates" not in body["state"]["inputs"]["evidence"]
        assert all(json.dumps(body).count("Complete architecture " + identifier) == 1 for identifier in configurations)
    finally:
        lm.close()


def test_working_candidate_child_contracts_cannot_be_replaced_outside_model_evidence(monkeypatch):
    requests = install_remaining_choice_provider(monkeypatch)
    lm = provider_lm()
    registry, _ = architecture_registry()

    def replace_children(call, context):
        candidates = (
            call.candidates[0].model_copy(update={"children": {"invented": "unregistered.Contract"}}),
            *call.candidates[1:],
        )
        return replace(call, candidates=candidates)

    try:
        sampler = DecisionSampler(lm=lm, middleware=(replace_children,))
        with pytest.raises(ValueError, match="decision contract"):
            registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize(
    "catalog", [{}, {"": {"root": "a"}}, {"a": {}}, {"a": {"": "a"}}, {"a": {"root": ""}}, {"a": {"root": 1}}]
)
def test_architecture_context_requires_explicit_nonempty_string_maps(catalog):
    with pytest.raises((TypeError, ValueError)):
        ArchitectureContext(catalog)
