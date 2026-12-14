"""Presentation ensembles preserve native decision semantics and stable identities."""

import asyncio
import copy
import json
import socket
from collections import Counter
from contextlib import asynccontextmanager
from functools import partial

import dspy
import optuna
import pytest
from dspy._vendor.lm15.transports import (
    AsyncTransportResponse,
    StdlibAsyncTransport,
    StdlibTransport,
    TransportResponse,
)
from dspy.experimental import Choice
from dspy.utils.callback import BaseCallback

from dspy_structure import DecisionSampler
from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ContractDescription,
    DecisionEvidence,
    ExcludeEvaluated,
    ObjectiveDescription,
    TrialHistory,
)
from dspy_structure.ensemble import (
    BalancedPermutations,
    EnsembleDecisionPredictor,
    EnsembleDecisionSampler,
    MeanLogProbability,
    MeanProbability,
    RandomPermutations,
)
from tests.test_architecture_middleware import architecture_registry
from tests.test_registry_build import Task
from tests.test_sampler import two_options
from tests.test_upstream_decision import chat_lm, provider_lm


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    native_socketpair, native_connect = socket.socketpair, socket.socket.connect

    def forbidden(*args, **kwargs):
        raise AssertionError("Ensemble tests cannot contact any real service")

    def internal_socketpair(*args, **kwargs):
        # Windows asyncio builds its internal wakeup socket pair using a local
        # connect. Permit only that construction, with no user coroutine active.
        with monkeypatch.context() as internal:
            internal.setattr(socket.socket, "connect", native_connect)
            return native_socketpair(*args, **kwargs)

    monkeypatch.setattr(socket, "socketpair", internal_socketpair)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def signature(ids=("a", "b", "c"), *, evidence_type=str, second=False):
    fields = {
        "evidence": (evidence_type, dspy.InputField(desc="The evidence to judge.")),
        "selection": (
            Choice[tuple((identifier, "Meaning of " + identifier) for identifier in ids)],
            dspy.OutputField(desc="Which implementation best fits the evidence?"),
        ),
    }
    if second:
        fields["approval"] = (Choice[("yes", "Approve"), ("no", "Decline")], dspy.OutputField(desc="Approve?"))
    return dspy.Signature(fields, "Judge the unchanged task evidence and available strategies.")


def evidence():
    return DecisionEvidence(
        parameter_id="root",
        contract=ContractDescription(name="fixture.Task", instructions="Classify", fields=()),
        trial_number=0,
        selections={},
        objective=ObjectiveDescription(direction="maximize"),
        architectures={identifier: {"root": identifier} for identifier in ("a", "b", "c", "retired")},
        implementations={
            identifier: {"description": "Meaning of " + identifier} for identifier in ("a", "b", "c", "retired")
        },
        task={"brief": "Unchanged application evidence"},
    )


def install_native_provider(monkeypatch, distribution=None, *, fail_at=None):
    """Keep native DSPy/provider conversion; intercept only sync/async HTTP bytes."""
    requests = []
    active_async_members = 0

    def response(request):
        assert request.url == "http://127.0.0.1:11434/v1/systemone"
        payload = json.loads(request.body)
        assert "messages" not in payload
        requests.append(payload)
        if len(requests) == fail_at:
            return 503, {"error": {"message": "offline member failure", "type": "server_error"}}
        answers = {}
        for name, question in payload["questions"].items():
            ids = tuple(question["criteria"])
            probabilities = (
                distribution(payload, name, ids)
                if distribution is not None
                else {identifier: float(index == 0) for index, identifier in enumerate(ids)}
            )
            answers[name] = {
                "type": "choice",
                "choice": max(probabilities, key=probabilities.get),
                "confidence": max(probabilities.values()),
                "probabilities": probabilities,
            }
        return 200, {"model": payload["model"], "answers": answers}

    def stream(self, request):
        status, body = response(request)
        return TransportResponse(
            status=status,
            reason="OK" if status == 200 else "Unavailable",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(body).encode()]),
            release=lambda consumed: None,
        )

    @asynccontextmanager
    async def astream(self, request):
        nonlocal active_async_members
        assert active_async_members == 0, "Native ensemble members must run sequentially"
        active_async_members += 1
        await asyncio.sleep(0)
        status, body = response(request)

        async def chunks():
            yield json.dumps(body).encode()

        async def release(consumed):
            return None

        try:
            yield AsyncTransportResponse(
                status=status,
                reason="OK" if status == 200 else "Unavailable",
                headers=[("Content-Type", "application/json")],
                http_version="HTTP/1.1",
                chunks=chunks(),
                release=release,
            )
        finally:
            active_async_members -= 1

    monkeypatch.setattr(StdlibTransport, "stream", stream)
    monkeypatch.setattr(StdlibAsyncTransport, "stream", astream)
    return requests


@pytest.mark.parametrize("strategy", [RandomPermutations(seed=31), BalancedPermutations(seed=31)])
def test_permutation_plans_are_reproducible_complete_and_do_not_change_input_ids(strategy):
    ids = ("alpha", "beta", "gamma", "delta", "epsilon")
    first = strategy(ids, 10)
    assert len(first) == 10 and all(len(order) == len(ids) and set(order) == set(ids) for order in first)
    assert first == strategy(ids, 10) == type(strategy)(seed=31)(ids, 10)
    assert ids == ("alpha", "beta", "gamma", "delta", "epsilon")


def test_balanced_rotations_expose_every_candidate_equally_in_each_position():
    ids = ("a", "b", "c", "d", "e")
    orders = BalancedPermutations(seed=8)(ids, 15)
    assert all(Counter(order[position] for order in orders) == dict.fromkeys(ids, 3) for position in range(len(ids)))
    partial = BalancedPermutations(seed=8)(ids, 3)
    assert len({order[0] for order in partial}) == 3


@pytest.mark.parametrize("aggregate", [MeanProbability(), MeanLogProbability()])
def test_pooling_aligns_by_label_and_normalizes_each_members_weight_scale(aggregate):
    result = aggregate([{"a": 9.0, "b": 1.0}, {"b": 90.0, "a": 10.0}])
    assert result == pytest.approx({"a": 0.5, "b": 0.5})
    assert tuple(result) == ("a", "b")
    assert aggregate([{"a": 1e308, "b": 1e308}, {"b": 1e-308, "a": 1e-308}]) == pytest.approx({"a": 0.5, "b": 0.5})


def test_log_pool_is_normalized_geometric_mean_with_explicit_zero_veto():
    aggregate = MeanLogProbability()
    assert aggregate([{"a": 0.9, "b": 0.1}, {"a": 0.5, "b": 0.5}]) == pytest.approx({"a": 0.75, "b": 0.25})
    assert aggregate([{"a": 0.0, "b": 1.0}, {"a": 1.0, "b": 1.0}]) == {"a": 0.0, "b": 1.0}
    with pytest.raises(ValueError, match="common positive support"):
        aggregate([{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}])
    assert MeanProbability()([{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}]) == {"a": 0.5, "b": 0.5}


def test_log_pool_does_not_turn_positive_extreme_weights_into_false_zero_vetoes():
    assert MeanLogProbability()([{"a": 1e308, "b": 1e-308}, {"a": 1e-308, "b": 1e308}]) == pytest.approx(
        {"a": 0.5, "b": 0.5}
    )


@pytest.mark.parametrize("aggregate", [MeanProbability(), MeanLogProbability()])
@pytest.mark.parametrize(
    "members",
    [
        [],
        [None],
        [{}],
        [{"": 1.0}],
        [{1: 1.0}],
        [{"a": 1.0}, {"b": 1.0}],
        [{"a": 1.0}, None],
        [{"a": 1.0}, {"a": 1.0, "b": 0.0}],
        [{"a": True}],
        [{"a": "1"}],
        [{"a": float("nan")}],
        [{"a": float("inf")}],
        [{"a": -1.0, "b": 2.0}],
        [{"a": 0.0, "b": 0.0}],
    ],
)
def test_pooling_rejects_invalid_probability_evidence(aggregate, members):
    with pytest.raises(ValueError):
        aggregate(members)


@pytest.mark.parametrize("aggregation", [MeanProbability(), MeanLogProbability()])
def test_actual_native_questions_and_structured_catalog_orders_rotate_together(monkeypatch, aggregation):
    requests = install_native_provider(
        monkeypatch, lambda body, name, ids: dict(zip(ids, (0.6, 0.3, 0.1), strict=True))
    )
    lm = provider_lm()
    inputs = evidence()
    original = inputs.model_dump_json()
    predictor = EnsembleDecisionPredictor(
        signature(evidence_type=DecisionEvidence),
        n=3,
        permutation=BalancedPermutations(seed=4),
        aggregation=aggregation,
    )
    predictor.set_lm(lm)
    try:
        result = predictor(evidence=inputs)
        expected = BalancedPermutations(seed=4)(("a", "b", "c"), 3)
        assert [tuple(body["questions"]["selection"]["criteria"]) for body in requests] == list(expected)
        for body, order in zip(requests, expected, strict=True):
            shared = body["state"]["inputs"]["evidence"]
            assert tuple(shared["architectures"]) == (*order, "retired")
            assert tuple(shared["implementations"]) == (*order, "retired")
            assert shared["task"] == inputs.task and shared["objective"] == inputs.objective.model_dump(mode="json")
            assert body["questions"]["selection"]["criteria"] == {
                identifier: "Meaning of " + identifier for identifier in order
            }
        assert inputs.model_dump_json() == original
        assert result.selection.probabilities == pytest.approx(dict.fromkeys(("a", "b", "c"), 1 / 3))
        assert result.selection.value == "a" and result.selection.confidence == pytest.approx(1 / 3)
    finally:
        lm.close()


def test_multiple_choice_outputs_use_their_own_aligned_distributions(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(second=True), n=6, permutation=BalancedPermutations(seed=19))
    predictor.set_lm(lm)
    try:
        result = predictor(evidence="Identical shared evidence")
        assert len(requests) == 6
        assert result.selection.probabilities == pytest.approx(dict.fromkeys(("a", "b", "c"), 1 / 3))
        assert result.approval.probabilities == {"yes": 0.5, "no": 0.5}
        assert result.selection.value == "a" and result.approval.value == "yes"
        assert all(tuple(body["questions"]) == ("selection", "approval") for body in requests)
    finally:
        lm.close()


def test_arbitrary_application_json_is_not_rewritten_as_a_structural_catalog(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    inputs = {"architectures": {"a": "Original first", "b": "Original second", "c": "Original third"}}
    predictor = EnsembleDecisionPredictor(signature(evidence_type=dict), n=3, permutation=BalancedPermutations(seed=4))
    predictor.set_lm(lm)
    try:
        predictor(evidence=inputs)
        assert all(body["state"]["inputs"]["evidence"] == inputs for body in requests)
        assert all(tuple(body["state"]["inputs"]["evidence"]["architectures"]) == ("a", "b", "c") for body in requests)
    finally:
        lm.close()


def test_cloning_preserves_instructions_demonstrations_callbacks_and_original_metadata(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    marker = BaseCallback()
    original = dspy.Predict(signature(), callbacks=[marker])
    original.set_lm(lm)
    original.fields["selection"] = {"instructions": {"task": "Choose using measured accuracy"}}
    original.set_criteria("selection", {identifier: {"meaning": identifier} for identifier in ("a", "b", "c")})
    original.demos = [dspy.Example(evidence="A selection demonstration", selection="b")]
    fields, demos = copy.deepcopy(original.fields), copy.deepcopy(original.demos)
    ensemble = EnsembleDecisionPredictor.from_predictor(original, n=3, permutation=BalancedPermutations(seed=3))
    try:
        ensemble(evidence="Current optimizer evidence")
        assert original.fields == fields and original.demos == demos
        assert ensemble.lm is original.lm is lm and ensemble.signature is original.signature
        assert ensemble.callbacks == original.callbacks == [marker]
        assert ensemble.fields is not original.fields and ensemble.demos is not original.demos
        assert all(body["state"]["instructions"] == original.signature.instructions for body in requests)
        assert all(body["state"]["demos"][0]["selection"] == "b" for body in requests)
        assert all(
            body["questions"]["selection"]["instructions"] == {"task": "Choose using measured accuracy"}
            for body in requests
        )
    finally:
        lm.close()


@pytest.mark.parametrize(
    "bad_plan",
    [
        lambda ids, n: None,
        lambda ids, n: [ids] * (n - 1),
        lambda ids, n: [("a", "b", "invented")] * n,
        lambda ids, n: [("a", "a", "b")] * n,
    ],
)
def test_malformed_permutation_plans_fail_before_any_native_member_call(monkeypatch, bad_plan):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=3, permutation=bad_plan)
    predictor.set_lm(lm)
    try:
        with pytest.raises((TypeError, ValueError)):
            predictor(evidence="No inference should occur")
        assert requests == []
    finally:
        lm.close()


def test_a_bad_later_question_plan_is_validated_before_the_first_native_member(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()

    def plan(ids, n):
        return [ids] * n if ids == ("a", "b", "c") else []

    predictor = EnsembleDecisionPredictor(signature(second=True), n=3, permutation=plan)
    predictor.set_lm(lm)
    try:
        with pytest.raises(ValueError):
            predictor(evidence="No inference should occur")
        assert requests == []
    finally:
        lm.close()


@pytest.mark.parametrize(
    "pooled", [None, {"wrong": 1.0}, {"a": True, "b": 0.0, "c": 0.0}, {"a": float("nan"), "b": 1.0, "c": 0.0}]
)
def test_custom_aggregation_results_cannot_change_or_corrupt_choice_probabilities(monkeypatch, pooled):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=2, aggregation=lambda members: pooled)
    predictor.set_lm(lm)
    try:
        with pytest.raises(ValueError):
            predictor(evidence="Valid member calls precede pooling")
        assert len(requests) == 2
    finally:
        lm.close()


def test_custom_callable_strategies_receive_aligned_member_ids(monkeypatch):
    original_member = {"a": 0.19, "b": 0.28, "c": 0.53}
    requests = install_native_provider(monkeypatch, lambda body, name, ids: dict(original_member))
    lm = provider_lm()
    seen = []

    def plan(ids, n):
        return [tuple(reversed(ids))] * n

    def pool(members):
        seen.extend(members)
        return {"c": 7.0, "b": 2.0, "a": 1.0}

    predictor = EnsembleDecisionPredictor(signature(), n=2, permutation=plan, aggregation=pool)
    predictor.set_lm(lm)
    try:
        result = predictor(evidence="Explicit custom strategies")
        assert len(requests) == len(seen) == 2
        assert all(tuple(member) == ("a", "b", "c") for member in seen)
        assert seen == [original_member, original_member]
        assert result.selection.probabilities == pytest.approx({"a": 0.1, "b": 0.2, "c": 0.7})
        assert result.selection.value == "c" and result.selection.confidence == 0.7
    finally:
        lm.close()


def test_sync_and_async_native_presentations_are_identical_and_sequential(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=3, permutation=BalancedPermutations(seed=11))
    predictor.set_lm(lm)
    try:
        synchronous = predictor(evidence="Same evidence")
        first = copy.deepcopy(requests)
        asynchronous = asyncio.run(predictor.acall(evidence="Same evidence"))
        assert requests[3:] == first
        assert asynchronous.selection == synchronous.selection
        assert len(requests) == 6
    finally:
        lm.close()


def test_native_member_error_propagates_without_partial_pool_or_retry(monkeypatch):
    requests = install_native_provider(monkeypatch, fail_at=2)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=4)
    predictor.set_lm(lm)
    try:
        with pytest.raises(Exception, match="offline member failure"):
            predictor(evidence="Member two fails")
        assert len(requests) == 2
    finally:
        lm.close()


@pytest.mark.parametrize(
    "options", [{"n": 0}, {"n": -1}, {"n": True}, {"n": 1.5}, {"permutation": 1}, {"aggregation": 1}]
)
def test_ensemble_configuration_rejects_invalid_counts_and_noncallable_strategies(options):
    with pytest.raises((TypeError, ValueError)):
        EnsembleDecisionPredictor(signature(), **options)
    lm = provider_lm()
    try:
        with pytest.raises((TypeError, ValueError)):
            EnsembleDecisionSampler(lm=lm, **options)
    finally:
        lm.close()


@pytest.mark.parametrize("strategy", [RandomPermutations, BalancedPermutations])
@pytest.mark.parametrize("seed", [True, 1.5, "a seed"])
def test_permutation_strategy_seeds_are_explicit_integers_or_none(strategy, seed):
    with pytest.raises(ValueError):
        strategy(seed=seed)


@pytest.mark.parametrize("strategy", [RandomPermutations(seed=None), BalancedPermutations(seed=None)])
def test_unseeded_presentation_strategies_still_return_complete_permutations(strategy):
    orders = strategy(("a", "b", "c"), 5)
    assert len(orders) == 5 and all(set(order) == {"a", "b", "c"} for order in orders)


@pytest.mark.parametrize("strategy", [RandomPermutations(), BalancedPermutations()])
@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_presentation_strategies_reject_invalid_member_counts(strategy, n):
    with pytest.raises(ValueError, match="positive integer"):
        strategy(("a", "b"), n)


@pytest.mark.parametrize("strategy", [RandomPermutations(), BalancedPermutations()])
@pytest.mark.parametrize("ids", [(), ("",), ("a", "a"), (1, 2)])
def test_permutation_strategies_require_unique_nonempty_string_ids(strategy, ids):
    with pytest.raises(ValueError):
        strategy(ids, 2)


def test_only_native_decision_models_are_accepted(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = chat_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=2)
    predictor.set_lm(lm)
    try:
        with pytest.raises(TypeError, match="native decision"):
            predictor(evidence="Ordinary chat is not a probability source")
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize("capability", [None, 1, "true"])
def test_native_decision_capability_must_be_exactly_true(monkeypatch, capability):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=2)
    predictor.set_lm(lm)
    monkeypatch.setattr(type(lm), "supports_decision_requests", capability)
    try:
        with pytest.raises(TypeError, match="native decision"):
            predictor(evidence="Truth-like capabilities are not sufficient")
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize(
    "bad_signature", ["evidence -> answer", dspy.Signature({"evidence": (str, dspy.InputField())})]
)
def test_nonchoice_or_absent_outputs_are_rejected_before_native_calls(monkeypatch, bad_signature):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(bad_signature, n=2)
    predictor.set_lm(lm)
    try:
        with pytest.raises(ValueError):
            predictor(evidence="Invalid decision outputs")
        assert not requests
    finally:
        lm.close()


def test_generation_config_and_choice_weights_are_rejected_before_calls(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    predictor = EnsembleDecisionPredictor(signature(), n=2)
    predictor.set_lm(lm)
    try:
        with pytest.raises(ValueError, match="config"):
            predictor(evidence="Native decisions", config={"temperature": 0.8})
        predictor.fields["selection"] = {"weights": {"a": 1, "b": 2, "c": 3}}
        with pytest.raises(ValueError, match="weights"):
            predictor(evidence="Native decisions")
        assert not requests
    finally:
        lm.close()


def test_per_call_signature_lm_and_demos_follow_native_predict_without_mutating_defaults(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    original = signature()
    override = signature(ids=("other-a", "other-b"))
    predictor = EnsembleDecisionPredictor(original, n=2, permutation=BalancedPermutations(seed=2))
    try:
        result = predictor(
            evidence="Per-call input",
            signature=override,
            lm=lm,
            demos=[dspy.Example(evidence="Demo evidence", selection="other-b")],
            config={},
        )
        assert result.selection.probabilities == {"other-a": 0.5, "other-b": 0.5}
        assert all(body["state"]["demos"][0]["selection"] == "other-b" for body in requests)
        assert predictor.signature is original and predictor.lm is None and predictor.demos == []
    finally:
        lm.close()


def test_from_predictor_rejects_custom_subclasses_instead_of_discarding_their_behavior():
    class CustomPredict(dspy.Predict):
        pass

    for predictor in (object(), CustomPredict(signature()), EnsembleDecisionPredictor(signature())):
        with pytest.raises(TypeError, match="plain native"):
            EnsembleDecisionPredictor.from_predictor(predictor)


def test_from_predictor_requires_a_valid_signature_and_keeps_generation_config_explicit(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    original = dspy.Predict(signature())
    original.signature = None
    with pytest.raises(TypeError, match="native DSPy Signature"):
        EnsembleDecisionPredictor.from_predictor(original)
    original.signature = signature()
    original.set_lm(lm)
    original.update_config(temperature=0.8)
    cloned = EnsembleDecisionPredictor.from_predictor(original)
    try:
        assert cloned.config == original.config == {"temperature": 0.8}
        assert cloned.config is not original.config
        with pytest.raises(ValueError, match="config"):
            cloned(evidence="Native generation config remains unsupported")
        assert not requests
    finally:
        lm.close()


def test_native_choice_annotations_with_nonstring_values_are_rejected(monkeypatch):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    numeric = dspy.Signature({"selection": (Choice[(1, "One"), (2, "Two")], dspy.OutputField(desc="Choose a number"))})
    predictor = EnsembleDecisionPredictor(numeric, n=2)
    predictor.set_lm(lm)
    try:
        with pytest.raises(ValueError, match="string IDs"):
            predictor()
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize("construction", ["convenience", "factory"])
def test_sampler_restriction_and_exhaustion_keep_native_domains_and_one_decision_count(monkeypatch, construction):
    requests = install_native_provider(monkeypatch)
    lm = provider_lm()
    registry, architectures = architecture_registry()
    middleware = (ArchitectureContext(architectures), ContractContext(), TrialHistory(), ExcludeEvaluated())
    try:
        options = {"n": 3, "permutation": BalancedPermutations(seed=4)}
        sampler = (
            EnsembleDecisionSampler(lm=lm, seed=7, middleware=middleware, **options)
            if construction == "convenience"
            else DecisionSampler(
                lm=lm,
                seed=7,
                middleware=middleware,
                predictor_factory=partial(EnsembleDecisionPredictor, **options),
            )
        )
        study = optuna.create_study(sampler=sampler)
        for _ in range(3):
            trial = study.ask()
            registry.build(Task, trial)
            study.tell(trial, 1.0)
        assert len({trial.params["root"] for trial in study.trials}) == 3
        assert all(trial.distributions["root"].choices == ("a", "b", "c") for trial in study.trials)
        assert len(requests) == 6 and sampler.decision_calls == 2
        assert [len(body["questions"]["selection"]["criteria"]) for body in requests] == [3, 3, 3, 2, 2, 2]
    finally:
        lm.close()


def test_ensemble_and_single_prediction_feed_the_same_one_seeded_sampler_draw(monkeypatch):
    requests = install_native_provider(monkeypatch, lambda body, name, ids: dict.fromkeys(ids, 1 / len(ids)))
    lm = provider_lm()
    selections = []
    try:
        for sampler in (
            DecisionSampler(lm=lm, seed=71, middleware=(ContractContext(),)),
            EnsembleDecisionSampler(lm=lm, seed=71, middleware=(ContractContext(),), n=4),
        ):
            study = optuna.create_study(sampler=sampler)
            registry = two_options()
            chosen = []
            for _ in range(12):
                trial = study.ask()
                registry.build(Task, trial)
                study.tell(trial, 1.0)
                chosen.append(trial.params["root"])
            assert sampler.decision_calls == 12
            selections.append(chosen)
        assert selections[0] == selections[1] and set(selections[0]) == {"a", "b"}
        assert len(requests) == 12 + 12 * 4
    finally:
        lm.close()
