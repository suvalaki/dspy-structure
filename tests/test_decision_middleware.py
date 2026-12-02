"""Typed preparation modifies native decision calls without changing actions."""

import inspect
import json
from dataclasses import replace

import dspy
import optuna
import pytest
from dspy.experimental import Choice
from dspy.utils.dummies import DummyLM

from dspy_structure import DecisionSampler, Registry
from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ContractExamples,
    DecisionEvidence,
    ImplementationCode,
    ImplementationContext,
    ObjectiveContext,
    SummarizeEvidence,
    TaskContext,
    TrialHistory,
    TrialObservations,
)
from tests.test_registry_build import AffineStep, Constant, Increment, Pipeline, SameSchema, Step, Task
from tests.test_sampler import two_options
from tests.test_upstream_decision import chat_lm, install_provider_response, provider_lm


def capture_into(records):
    def capture(call, context):
        records.append((call.evidence.model_dump(mode="json"), context))
        return call

    return capture


def test_public_dspy_modifications_reach_the_native_request(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()

    def wording(call, context):
        call.predictor.signature = call.predictor.signature.with_instructions("Use the measured objective evidence.")
        call.predictor.fields.setdefault("selection", {})["instructions"] = "Which candidate improves the program?"
        call.predictor.set_criteria("selection", {"a": "Authored first mechanism", "b": "Authored second mechanism"})
        return call

    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                ContractContext(),
                ObjectiveContext(metric="accuracy", scale=(0, 100), description="Correct selections as a percentage."),
                TaskContext(task={"description": "An application-owned task."}),
                wording,
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        two_options().build(Task, study.ask())
        body = requests[0][1]
        evidence = body["state"]["inputs"]["evidence"]
        assert isinstance(evidence, dict)
        assert "context" not in body["state"]["inputs"]
        assert evidence["objective"]["direction"] == "maximize"
        assert evidence["objective"]["metric"] == "accuracy"
        assert "An application-owned task." in json.dumps(evidence)
        assert body["state"]["instructions"] == "Use the measured objective evidence."
        assert body["questions"]["selection"] == {
            "type": "choice",
            "instructions": "Which candidate improves the program?",
            "criteria": {"a": "Authored first mechanism", "b": "Authored second mechanism"},
        }
    finally:
        lm.close()


def test_ordered_stages_get_independent_context_snapshots(monkeypatch):
    install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()
    visited = []

    def first(call, context):
        visited.append("first")
        context.selections["untrusted-local-mutation"] = "a"
        context.completed_trials[0].observations["note"] = "local mutation"
        return replace(call, evidence=call.evidence.model_copy(update={"additional": {"stage": "first"}}))

    def second(call, context):
        visited.append("second")
        assert call.evidence.additional == {"stage": "first"}
        assert "untrusted-local-mutation" not in context.selections
        assert context.completed_trials[0].observations == {"note": "stored original"}
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(first, second))
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=1, user_attrs={"observations": {"note": "stored original"}}))
        two_options().build(Task, study.ask())
        assert visited == ["first", "second"]
        assert study.trials[0].user_attrs["observations"] == {"note": "stored original"}
    finally:
        lm.close()


def test_each_stage_is_validated_before_the_next_stage(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    later = []

    def invalid(call, context):
        return replace(call, evidence=call.evidence.model_copy(update={"trial_number": 999}))

    def repair(call, context):
        later.append(True)
        return replace(call, evidence=call.evidence.model_copy(update={"trial_number": context.trial_number}))

    try:
        sampler = DecisionSampler(lm=lm, middleware=(invalid, repair))
        with pytest.raises(ValueError):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not later
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


@pytest.mark.parametrize("change", ["output", "input", "weights", "generation", "selections", "parameter", "direction"])
def test_middleware_cannot_change_the_sampling_contract(monkeypatch, change):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()

    def tamper(call, context):
        if change == "output":
            call.predictor.signature = call.predictor.signature.with_updated_fields(
                "selection", type_=Choice["invented"]
            )
        elif change == "input":
            call.predictor.signature = call.predictor.signature.with_updated_fields("evidence", type_=str)
        elif change == "weights":
            call.predictor.fields["selection"] = {"weights": {"a": 1, "b": 2}}
        elif change == "generation":
            call.predictor.config["temperature"] = 1
        elif change == "selections":
            call.evidence.selections["invented"] = "a"
        elif change == "parameter":
            call = replace(call, evidence=call.evidence.model_copy(update={"parameter_id": "another-slot"}))
        else:
            objective = call.evidence.objective.model_copy(update={"direction": "minimize"})
            call = replace(call, evidence=call.evidence.model_copy(update={"objective": objective}))
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(tamper,))
        study = optuna.create_study(direction="maximize", sampler=sampler)
        with pytest.raises((TypeError, ValueError)):
            two_options().build(Task, study.ask())
        assert requests == []
    finally:
        lm.close()


def test_replacing_the_decision_lm_is_rejected_before_inference(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm, other = provider_lm(), chat_lm()

    def replace_lm(call, context):
        call.predictor.set_lm(other)
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(replace_lm,))
        with pytest.raises((TypeError, ValueError)):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert requests == []
    finally:
        lm.close()
        other.close()


def test_middleware_errors_propagate_without_request_or_fallback(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()

    def broken(call, context):
        raise RuntimeError("application preparation failed")

    try:
        sampler = DecisionSampler(lm=lm, middleware=(broken,))
        with pytest.raises(RuntimeError, match="application preparation failed"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
        assert sampler.decisions == {}
    finally:
        lm.close()


@pytest.mark.parametrize("part", ["predictor", "evidence", "signature"])
def test_invalid_prepared_call_representations_fail_before_inference(monkeypatch, part):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()

    def invalid(call, context):
        if part == "predictor":
            return replace(call, predictor=object())
        if part == "evidence":
            return replace(call, evidence={"arbitrary": "untyped"})
        call.predictor.signature = object()
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(invalid,))
        with pytest.raises(TypeError):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


def test_dspy_module_can_be_a_deterministic_middleware(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()

    class AddEvidence(dspy.Module):
        def forward(self, call, context):
            return replace(call, evidence=call.evidence.model_copy(update={"task": {"from_module": "deterministic"}}))

    try:
        sampler = DecisionSampler(lm=lm, middleware=(AddEvidence(),))
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert requests[0][1]["state"]["inputs"]["evidence"]["task"] == {"from_module": "deterministic"}
    finally:
        lm.close()


def test_native_history_minimizes_and_observations_are_explicitly_filtered(monkeypatch):
    install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, seen = provider_lm(), []
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                TrialHistory(recent=1, include_best=True),
                TrialObservations(keys=("approved",), limit=1),
                capture_into(seen),
            ),
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=0.1, user_attrs={"observations": {"approved": "best"}}))
        study.add_trial(
            optuna.trial.create_trial(
                value=0.7, user_attrs={"observations": {"approved": "recent", "other": "private"}}
            )
        )
        study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.PRUNED))
        two_options().build(Task, study.ask())
        evidence, context = seen[0]
        assert evidence["objective"]["direction"] == "minimize"
        assert [record["number"] for record in evidence["history"]] == [0, 1]
        assert len(context.completed_trials) == 2
        assert len(evidence["observations"]) == 1
        assert "private" not in json.dumps(evidence)
        assert all(not record.get("observations") for record in evidence["history"])
    finally:
        lm.close()


def test_empty_pipeline_omits_opt_in_history_and_examples(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm, middleware=())
        study = optuna.create_study(sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=1, user_attrs={"observations": {"secret": "not requested"}}))
        two_options().build(Task, study.ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert evidence["history"] == []
        assert evidence["observations"] == {}
        assert evidence["examples"] == []
        assert "not requested" not in json.dumps(evidence)
    finally:
        lm.close()


def test_contract_examples_are_filtered_and_explicit_implementation_catalog_is_complete(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()
    task_examples = [dspy.Example(x=2, y=3).with_inputs("x"), dspy.Example(x=4, y=5).with_inputs("x")]
    examples = ContractExamples(
        examples={Task: task_examples, SameSchema: [{"inputs": {"x": 99}, "outputs": {"y": 100}}]}, limit=1
    )
    details = ImplementationContext(
        details={"a": {"prompt": "Explicit bound instructions"}, "ineligible": "unrelated source"}
    )
    try:
        sampler = DecisionSampler(lm=lm, middleware=(examples, details))
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert len(evidence["examples"]) == 1
        assert evidence["examples"][0]["inputs"] == {"x": 2}
        assert evidence["examples"][0]["outputs"] == {"y": 3}
        assert "Explicit bound instructions" in json.dumps(evidence["implementations"])
        assert evidence["implementations"]["ineligible"] == "unrelated source"
        assert "unrelated source" in json.dumps(evidence)
    finally:
        lm.close()


def nested_registry():
    registry = Registry()
    registry.register(Task, Pipeline, id="pipeline", children={"first": Step, "second": Step})
    registry.register(Step, Increment, id="a", description="Increment by the configured amount")
    registry.register(Step, AffineStep, id="b", description="Apply an affine transform")
    registry.adapter("a")(lambda build: Increment())
    registry.adapter("b")(lambda build: AffineStep())
    registry.adapter("pipeline")(lambda build: Pipeline(build.child("first"), build.child("second")))
    return registry


def test_generic_choice_descriptions_and_child_contracts_appear_once_in_native_criteria(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 1.0})
    lm, registry = provider_lm(), Registry()
    registry.register(
        Task,
        Pipeline,
        id="a",
        description="A parent pipeline choice with two direct steps",
        children={"first": Step, "second": Step},
    )
    registry.register(Task, Constant, id="b", description="A direct constant choice")
    registry.adapter("a")(lambda build: Pipeline(build.child("first"), build.child("second")))
    registry.adapter("b")(lambda build: Constant())
    try:
        sampler = DecisionSampler(lm=lm, middleware=(ContractContext(),))
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        body = requests[0][1]
        evidence = body["state"]["inputs"]["evidence"]
        children = dict.fromkeys(("first", "second"), Step.__module__ + "." + Step.__qualname__)
        assert body["questions"]["selection"]["criteria"] == {
            "a": "A parent pipeline choice with two direct steps\nDirect child contracts: " + json.dumps(children),
            "b": "A direct constant choice",
        }
        assert "candidates" not in evidence
        assert json.dumps(body).count("A parent pipeline choice with two direct steps") == 1
        assert json.dumps(body).count("A direct constant choice") == 1
    finally:
        lm.close()


def test_removed_evidence_candidate_field_is_rejected_instead_of_ignored(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()

    def restore_removed_schema(call, context):
        legacy = {**call.evidence.model_dump(), "candidates": context.candidates}
        with pytest.raises(ValueError, match="Extra inputs are not permitted"):
            DecisionEvidence.model_validate(legacy)
        # model_copy skips validation, so the sampler must validate it again.
        return replace(call, evidence=call.evidence.model_copy(update={"candidates": context.candidates}))

    try:
        sampler = DecisionSampler(lm=lm, middleware=(restore_removed_schema,))
        with pytest.raises((TypeError, ValueError)):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize("candidates", [None, [], ({"id": "a"},), ("a", "b")])
def test_working_candidates_require_a_tuple_of_typed_descriptions(monkeypatch, candidates):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        sampler = DecisionSampler(lm=lm, middleware=(lambda call, context: replace(call, candidates=candidates),))
        with pytest.raises(TypeError, match="tuple of CandidateDescription"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize("code_first", [False, True])
def test_registered_variants_share_one_source_without_losing_their_bound_prompts(monkeypatch, code_first):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), two_options()
    source_calls = []
    original = inspect.getsource

    def source(implementation):
        source_calls.append(implementation)
        return original(implementation)

    monkeypatch.setattr(inspect, "getsource", source)
    code = ImplementationCode(registry=registry)
    prompts = ImplementationContext(details={"a": {"prompt": "Bound prompt A"}, "b": {"prompt": "Bound prompt B"}})
    stages = (code, prompts) if code_first else (prompts, code)
    try:
        sampler = DecisionSampler(lm=lm, middleware=stages)
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        qualified_name = Constant.__module__ + "." + Constant.__qualname__
        assert source_calls == [Constant]
        assert set(evidence["sources"]) == {qualified_name}
        assert evidence["sources"][qualified_name] == {
            "available": True,
            "source": original(Constant),
            "truncated": False,
        }
        for identifier in ("a", "b"):
            assert evidence["implementations"][identifier] == {
                "prompt": "Bound prompt " + identifier.upper(),
                "contract": Task.__module__ + "." + Task.__qualname__,
                "source_ref": qualified_name,
            }
        assert "candidates" not in evidence
    finally:
        lm.close()


def test_cached_source_snapshots_are_detached_between_decisions(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), two_options()
    seen = []

    def alter_first_snapshot(call, context):
        reference = call.evidence.implementations["a"]["source_ref"]
        seen.append(call.evidence.sources[reference].source)
        if len(seen) == 1:
            call.evidence.sources[reference] = call.evidence.sources[reference].model_copy(
                update={"source": "An application-local source annotation"}
            )
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(ImplementationCode(registry=registry), alter_first_snapshot))
        study = optuna.create_study(sampler=sampler)
        for _ in range(2):
            trial = study.ask()
            registry.build(Task, trial)
            study.tell(trial, 1.0)
        assert len(requests) == 2
        assert seen[0] == seen[1]
        assert "class Constant" in seen[1]
        assert "application-local" not in json.dumps(requests[1][1])
    finally:
        lm.close()


def test_conflicting_sources_with_the_same_qualified_name_fail_before_inference(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm, registry = provider_lm(), Registry()
    first = type("CollidingImplementation", (Constant,), {"__module__": __name__})
    second = type("CollidingImplementation", (Constant,), {"__module__": __name__})
    registry.register(Task, first, id="a")
    registry.register(Task, second, id="b")
    registry.adapter("a")(lambda build: first())
    registry.adapter("b")(lambda build: second())
    monkeypatch.setattr(inspect, "getsource", lambda implementation: "class " + str(id(implementation)))
    try:
        sampler = DecisionSampler(lm=lm, middleware=(ImplementationCode(registry=registry),))
        with pytest.raises(ValueError, match="conflicting source definitions"):
            registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


def test_nested_decisions_receive_fresh_calls_and_reuse_only_static_source(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), nested_registry()
    source_calls, predictors, snapshots = [], [], []
    original = inspect.getsource

    def source(implementation):
        source_calls.append(implementation)
        return original(implementation)

    def capture(call, context):
        predictors.append(call.predictor)
        snapshots.append(call.evidence.model_dump(mode="json"))
        return call

    monkeypatch.setattr(inspect, "getsource", source)
    try:
        sampler = DecisionSampler(lm=lm, middleware=(ImplementationCode(registry=registry), capture))
        study = optuna.create_study(sampler=sampler)
        assert registry.build(Task, study.ask())(x=2).y == 4
        assert len(requests) == 2
        assert predictors[0] is not predictors[1]
        assert snapshots[0]["parameter_id"].endswith("first")
        assert snapshots[1]["parameter_id"].endswith("second")
        assert len(snapshots[1]["selections"]) == len(snapshots[0]["selections"]) + 1
        assert set(source_calls) == {Pipeline, Increment, AffineStep}
        assert len(source_calls) == 3
        assert "class Increment" in json.dumps(snapshots[0]["sources"])
        assert "class Pipeline" in json.dumps(snapshots[0]["sources"])
    finally:
        lm.close()


def test_code_reports_unavailable_source_explicitly(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), two_options()

    def missing(implementation):
        raise OSError("source file unavailable")

    monkeypatch.setattr(inspect, "getsource", missing)
    try:
        sampler = DecisionSampler(
            lm=lm, middleware=(ImplementationCode(registry=registry, max_chars_per_component=12),)
        )
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert all(item["available"] is False for item in evidence["sources"].values())
        assert all(item["source"] is None for item in evidence["sources"].values())
        assert set(evidence["implementations"]) == {"a", "b"}
        assert len(evidence["sources"]) == 1
    finally:
        lm.close()


def test_source_excerpts_are_bounded_and_preserve_authored_variant_details(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), two_options()
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                ImplementationContext(details={"a": "An explicitly bound variant"}),
                ImplementationCode(registry=registry, max_chars_per_component=12),
            ),
        )
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        details = evidence["implementations"]
        source = evidence["sources"][details["a"]["source_ref"]]
        assert details["a"]["description"] == "An explicitly bound variant"
        assert source["available"] is True
        assert source["truncated"] is True
        assert len(source["source"]) == 12
    finally:
        lm.close()


@pytest.mark.parametrize("authored", [{"prompt": "Bound authored prompt"}, "Bound authored prompt"])
def test_authored_variant_details_after_code_keep_both_sources(monkeypatch, authored):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), two_options()
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                ImplementationCode(registry=registry),
                ImplementationContext(details={"a": authored}),
            ),
        )
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        details = evidence["implementations"]["a"]
        assert "class Constant" in evidence["sources"][details["source_ref"]]["source"]
        assert "Bound authored prompt" in json.dumps(details)
    finally:
        lm.close()


def test_reading_implementation_source_never_executes_constructors_or_adapters(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm, registry, invoked = provider_lm(), Registry(), []
    registry.register(Task, Constant, id="a")
    registry.register(Task, Constant, id="b")

    def construct(offset):
        invoked.append(offset)
        return Constant(offset=offset)

    registry.adapter("a")(lambda build: construct(1))
    registry.adapter("b")(lambda build: construct(2))

    def stop_after_inspection(call, context):
        reference = call.evidence.implementations["a"]["source_ref"]
        assert "class Constant" in call.evidence.sources[reference].source
        raise RuntimeError("stop before selection and construction")

    try:
        sampler = DecisionSampler(lm=lm, middleware=(ImplementationCode(registry=registry), stop_after_inspection))
        with pytest.raises(RuntimeError, match="stop before selection"):
            registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert not invoked
        assert not requests
    finally:
        lm.close()


@pytest.mark.parametrize("wrong_contract", [False, True])
def test_source_catalog_can_include_other_contracts_without_changing_choices(monkeypatch, wrong_contract):
    requests = install_provider_response(monkeypatch)
    lm, source_registry = provider_lm(), Registry()
    if wrong_contract:
        source_registry.register(SameSchema, dspy.Predict, id="a")
        source_registry.register(SameSchema, dspy.Predict, id="b")
    try:
        sampler = DecisionSampler(lm=lm, middleware=(ImplementationCode(registry=source_registry),))
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert tuple(requests[0][1]["questions"]["selection"]["criteria"]) == ("a", "b")
        assert "candidates" not in evidence
        if wrong_contract:
            assert evidence["implementations"]["a"]["contract"].endswith(".SameSchema")
        else:
            assert evidence["implementations"] == {}
    finally:
        lm.close()


def test_history_can_exclude_an_older_best_and_match_string_contract_examples(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()
    name = Task.__module__ + "." + Task.__qualname__
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                TrialHistory(recent=1, include_best=False),
                ContractExamples(examples={name: [{"inputs": {"x": 3}, "outputs": {"y": 4}}]}),
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.add_trial(optuna.trial.create_trial(value=1))
        study.add_trial(optuna.trial.create_trial(value=0.2))
        two_options().build(Task, study.ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert [row["number"] for row in evidence["history"]] == [1]
        assert evidence["examples"] == [{"inputs": {"x": 3}, "outputs": {"y": 4}}]
    finally:
        lm.close()


def test_task_examples_and_authored_details_are_copied_at_stage_construction(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()
    task = {"labels": ["first", "second"]}
    details = {"a": {"prompt": ["stable authored variant"]}}
    records = {Task: [{"inputs": {"x": 1}, "outputs": {"y": 2}}]}
    stages = TaskContext(task=task), ImplementationContext(details=details), ContractExamples(examples=records)
    task["labels"].append("not part of the stage")
    details["a"]["prompt"].append("mutated later")
    records[Task][0]["outputs"]["y"] = 999
    try:
        sampler = DecisionSampler(lm=lm, middleware=stages)
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert evidence["task"] == {"labels": ["first", "second"]}
        assert evidence["implementations"]["a"] == {"prompt": ["stable authored variant"]}
        assert evidence["examples"][0]["outputs"] == {"y": 2}
    finally:
        lm.close()


@pytest.mark.parametrize("part", ["instructions", "criteria", "demonstration"])
def test_entire_prepared_call_is_bounded_before_native_inference(monkeypatch, part):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()

    def oversized(call, context):
        if part == "instructions":
            call.predictor.signature = call.predictor.signature.with_instructions("long " * 10000)
        elif part == "criteria":
            call.predictor.set_criteria("selection", {"a": "long " * 10000, "b": "b"})
        else:
            call.predictor.demos = [dspy.Example(evidence={"extra": "long " * 10000}, selection="a")]
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(oversized,), max_context_chars=8000)
        with pytest.raises(ValueError, match="max_context_chars"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


def test_oversized_base_call_is_rejected_before_optional_summarization(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    summary_lm = DummyLM([{"summary": "This must never be requested."}])
    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(SummarizeEvidence(lm=summary_lm, sections=("task",)),),
            max_context_chars=1,
        )
        with pytest.raises(ValueError, match="max_context_chars"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert summary_lm.history == []
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


def test_oversized_middleware_expansion_stops_before_a_later_summarizer(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    summary_lm = DummyLM([{"summary": "This must never be requested."}])
    entered = []

    def expand(call, context):
        # Reaching this stage proves the base call satisfied the bound first.
        entered.append(True)
        return TaskContext(task={"large": "task evidence " * 3000})(call, context)

    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(expand, SummarizeEvidence(lm=summary_lm, sections=("task",))),
            max_context_chars=8000,
        )
        with pytest.raises(ValueError, match="max_context_chars"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert entered == [True]
        assert summary_lm.history == []
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


@pytest.mark.parametrize("description", ["", "${selection}"])
def test_missing_selection_question_stops_before_a_later_summarizer(monkeypatch, description):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    summary_lm = DummyLM([{"summary": "This must never be requested."}])
    entered = []

    def remove_question(call, context):
        # Reaching this stage proves the base call contained a valid question.
        entered.append(True)
        call.predictor.signature = call.predictor.signature.with_updated_fields("selection", desc=description)
        return call

    try:
        sampler = DecisionSampler(
            lm=lm,
            middleware=(remove_question, SummarizeEvidence(lm=summary_lm, sections=("task",))),
        )
        with pytest.raises(ValueError, match="nonempty description or explicit instructions"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert entered == [True]
        assert summary_lm.history == []
        assert not requests
        assert sampler.decision_calls == 0
    finally:
        lm.close()


def test_selection_demonstrations_and_structured_question_instructions_reach_native_dspy(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 1.0})
    lm = provider_lm()

    def demonstrations(call, context):
        call.predictor.demos = [dspy.Example(evidence=call.evidence, selection="a")]
        call.predictor.signature = call.predictor.signature.with_updated_fields("selection", desc="")
        call.predictor.fields["selection"] = {"instructions": {"task": "Choose an eligible strategy"}}
        return call

    try:
        sampler = DecisionSampler(lm=lm, middleware=(demonstrations,))
        trial = optuna.create_study(sampler=sampler).ask()
        two_options().build(Task, trial)
        body = requests[0][1]
        assert body["state"]["demos"][0]["selection"] == "a"
        assert body["questions"]["selection"]["instructions"] == {"task": "Choose an eligible strategy"}
        assert trial.params["root"] == "b"
    finally:
        lm.close()


def test_multiobjective_studies_fail_before_any_native_decision(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        study = optuna.create_study(directions=("maximize", "minimize"), sampler=DecisionSampler(lm=lm))
        with pytest.raises(ValueError, match="single-objective"):
            two_options().build(Task, study.ask())
        assert not requests
    finally:
        lm.close()


def test_summary_uses_only_explicit_generative_lm_and_sections(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm = provider_lm()
    summary_lm = DummyLM([{"summary": "A prepared summary of task evidence."}])
    try:
        stage = SummarizeEvidence(lm=summary_lm, sections=("task",))
        assert len(summary_lm.history) == 0
        sampler = DecisionSampler(lm=lm, middleware=(TaskContext(task={"brief": "Explicit task context"}), stage))
        two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert len(summary_lm.history) == 1
        assert len(requests) == 1
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        assert "A prepared summary of task evidence." in json.dumps(evidence)
    finally:
        lm.close()


def test_explicit_source_summary_receives_referenced_code_and_architecture_maps(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 1.0, "b": 0.0})
    lm, registry = provider_lm(), two_options()
    summary_lm = DummyLM([{"summary": "Two configured variants share the same implementation source."}])
    try:
        stage = SummarizeEvidence(lm=summary_lm, sections=("implementations", "sources", "architectures"))
        sampler = DecisionSampler(
            lm=lm,
            middleware=(
                ArchitectureContext({"a": {"root": "variant-a"}, "b": {"root": "variant-b"}}),
                ImplementationCode(registry=registry),
                TaskContext(task={"private_note": "Task evidence was not selected for summarization"}),
                stage,
            ),
        )
        registry.build(Task, optuna.create_study(sampler=sampler).ask())
        assert len(summary_lm.history) == 1
        material = json.dumps(summary_lm.history[0]["messages"])
        assert "source_ref" in material
        assert "class Constant" in material
        assert "architectures" in material and "variant-a" in material and "variant-b" in material
        assert "Task evidence was not selected" not in material
        evidence = requests[0][1]["state"]["inputs"]["evidence"]
        source_ref = evidence["implementations"]["a"]["source_ref"]
        assert "class Constant" in evidence["sources"][source_ref]["source"]
        assert evidence["implementations"]["b"]["source_ref"] == source_ref
        assert evidence["additional"]["summary"] == "Two configured variants share the same implementation source."
    finally:
        lm.close()


@pytest.mark.parametrize("sections", [(), ("unknown",), ("task", "task"), "task"])
def test_summary_sections_are_explicit_and_valid(sections):
    with pytest.raises(ValueError):
        SummarizeEvidence(lm=DummyLM([]), sections=sections)


def test_summary_rejects_native_decision_models_and_empty_generated_material(monkeypatch):
    requests = install_provider_response(monkeypatch)
    lm = provider_lm()
    try:
        with pytest.raises(TypeError, match="generative"):
            SummarizeEvidence(lm=lm)
        with pytest.raises(TypeError, match="generative"):
            SummarizeEvidence(lm=object())
        stage = SummarizeEvidence(lm=DummyLM([{"summary": "   "}]), sections=("task",))
        sampler = DecisionSampler(lm=lm, middleware=(stage,))
        with pytest.raises(ValueError, match="nonempty summary"):
            two_options().build(Task, optuna.create_study(sampler=sampler).ask())
        assert not requests
    finally:
        lm.close()


def test_old_callback_and_history_constructor_options_are_removed():
    lm = provider_lm()
    try:
        for options in ({"context": lambda value: value}, {"history": 2}):
            with pytest.raises(TypeError):
                DecisionSampler(lm=lm, **options)
    finally:
        lm.close()


@pytest.mark.parametrize(
    "construct",
    [
        lambda: TrialHistory(recent=-1),
        lambda: TrialHistory(recent=True),
        lambda: TrialHistory(include_best="yes"),
        lambda: ContractExamples(examples={}, limit=-1),
        lambda: ContractExamples(examples={}, limit=True),
        lambda: TrialObservations(keys=("x",), limit=-1),
        lambda: TrialObservations(keys="not a key sequence"),
        lambda: TrialObservations(keys=("x", "x")),
        lambda: TrialObservations(keys=("",)),
        lambda: ImplementationCode(registry=two_options(), max_chars_per_component=0),
        lambda: ImplementationCode(registry=object()),
        lambda: ObjectiveContext(scale=(100, 0)),
        lambda: ObjectiveContext(scale=(0, float("inf"))),
        lambda: TaskContext(task={"invalid": object()}),
        lambda: ImplementationContext(details={"a": object()}),
        lambda: ImplementationContext(details={"a": float("nan")}),
        lambda: ContractExamples(examples={object(): []}),
        lambda: ContractExamples(examples={Task: [], Task.__module__ + "." + Task.__qualname__: []}),
        lambda: ContractExamples(examples={Task: [{"inputs": {"x": 1}}]}),
        lambda: ContractExamples(examples={Task: [dspy.Example(x=1, y=2)]}),
    ],
)
def test_invalid_stage_configuration_fails_before_a_decision(construct):
    with pytest.raises((TypeError, ValueError)):
        construct()
