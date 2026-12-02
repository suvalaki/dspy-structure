"""The fixed comparison portfolio executes all 39 native configurations offline."""

import json
from collections import Counter
from dataclasses import FrozenInstanceError

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

from dspy_structure import Build, Registry
from dspy_structure.typed_module import typed_contract
from dspy_structure_cookbook_ag_news import recipe
from dspy_structure_cookbook_ag_news.comparison import (
    DirectRoot,
    DirectTopic,
    EvidenceRoot,
    ReviewedRoot,
    architecture_catalog,
    build_comparison,
    comparison_catalog,
)
from dspy_structure_cookbook_ag_news.data import metric
from dspy_structure_cookbook_ag_news.recipe import NewsTopic, TopicDecision, TopicEvidence, TopicVerification

CONFIGURATIONS = comparison_catalog()
ARCHITECTURES = architecture_catalog()


def completions(root):
    if root == "direct":
        return [{"answer": "science_technology"}]
    if root == "evidence":
        return [{"notes": "EVIDENCE_SENTINEL"}, {"answer": "science_technology"}]
    return [{"notes": "EVIDENCE_SENTINEL"}, {"answer": "business"}, {"answer": "science_technology"}]


def test_catalog_has_exactly_the_declared_fixed_space_and_fresh_maps():
    assert len(CONFIGURATIONS) == 39
    assert Counter(params["root"] for params in ARCHITECTURES.values()) == {"direct": 3, "evidence": 12, "reviewed": 24}
    assert len({json.dumps(params, sort_keys=True) for params in CONFIGURATIONS}) == 39
    changed = comparison_catalog()
    changed[0]["root"] = "changed"
    assert comparison_catalog()[0]["root"] == next(iter(ARCHITECTURES))
    changed_architectures = architecture_catalog()
    changed_architectures[next(iter(changed_architectures))]["root"] = "changed"
    assert architecture_catalog() == ARCHITECTURES
    for params in ARCHITECTURES.values():
        root = params["root"]
        slots = {path.split(".a:", 1)[1] for path in params if path != "root"}
        assert (
            slots
            == {
                "direct": {"direct"},
                "evidence": {"evidence", "decision"},
                "reviewed": {"evidence", "decision", "verification"},
            }[root]
        )
        assert all(path == "root" or path.startswith(f"root::{root}.a:") for path in params)


def test_comparison_build_is_offline_isolated_nominal_and_fingerprinted():
    lm = DummyLM([])
    with dspy.context(lm=lm):
        portfolio, other = build_comparison(), build_comparison()
    assert lm.history == []
    assert portfolio.registry is not other.registry
    assert portfolio.root_signature is NewsTopic
    assert DirectTopic is not NewsTopic
    assert list(DirectTopic.input_fields) == list(NewsTopic.input_fields)
    assert list(DirectTopic.output_fields) == list(NewsTopic.output_fields)
    assert portfolio.fingerprint == other.fingerprint
    assert len(portfolio.fingerprint) == 64
    assert int(portfolio.fingerprint, 16) >= 0
    assert tuple(dict(params) for params in portfolio.configurations) == comparison_catalog()
    with pytest.raises(FrozenInstanceError):
        portfolio.fingerprint = "changed"
    with pytest.raises(TypeError):
        portfolio.configurations[0]["root"] = "changed"
    assert [candidate.id for candidate in portfolio.registry.candidates(NewsTopic)] == list(ARCHITECTURES)
    assert all(candidate.description == "" for candidate in portfolio.registry.components)
    assert all(not candidate.children for candidate in portfolio.registry.components)
    assert portfolio.component_registry is not other.component_registry
    assert {key: dict(value) for key, value in portfolio.architectures.items()} == ARCHITECTURES
    with pytest.raises(TypeError):
        portfolio.architectures[next(iter(ARCHITECTURES))]["root"] = "changed"
    assert [
        len(portfolio.component_registry.candidates(contract))
        for contract in (DirectTopic, TopicEvidence, TopicDecision, TopicVerification)
    ] == [3, 4, 3, 2]


@pytest.mark.parametrize("params", CONFIGURATIONS)
def test_every_configuration_constructs_and_executes_real_native_dataflow(params):
    portfolio = build_comparison()
    trial = optuna.trial.FixedTrial(params)
    root = ARCHITECTURES[params["root"]]["root"]
    lm = DummyLM(completions(root))
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        program = portfolio.registry.build(portfolio.root_signature, trial)
        assert lm.history == []
        prediction = program(context="CONTEXT_SENTINEL", question="QUESTION_SENTINEL")
    assert type(program) is {"direct": DirectRoot, "evidence": EvidenceRoot, "reviewed": ReviewedRoot}[root]
    assert typed_contract(program) is NewsTopic
    assert prediction.answer == "science_technology"
    assert metric(dspy.Example(answer="science_technology", gold_answers=["science_technology"]), prediction) == 1.0
    assert trial.params == params
    expected_calls = {"direct": 1, "evidence": 2, "reviewed": 3}[root]
    assert len(lm.history) == len(program.named_predictors()) == expected_calls
    assert not any(isinstance(value, (Registry, Build, optuna.Study)) for value in vars(program).values())
    for entry in lm.history:
        messages = json.dumps(entry["messages"])
        assert "CONTEXT_SENTINEL" in messages and "QUESTION_SENTINEL" in messages
    if root != "direct":
        assert "EVIDENCE_SENTINEL" in lm.history[1]["messages"][-1]["content"]
    if root == "reviewed":
        last_inputs = lm.history[2]["messages"][-1]["content"]
        assert "EVIDENCE_SENTINEL" in last_inputs and "business" in last_inputs


def test_fixed_prompt_variants_are_distinct_and_have_fresh_predictor_state():
    portfolio = build_comparison()
    by_role = {"direct": {}, "evidence": {}, "decision": {}, "verification": {}}
    for params in CONFIGURATIONS:
        program = portfolio.registry.build(NewsTopic, optuna.trial.FixedTrial(params))
        for path, identifier in ARCHITECTURES[params["root"]].items():
            if path == "root":
                continue
            slot = path.rsplit(".a:", 1)[1]
            instructions = getattr(program, slot).predict.signature.instructions
            by_role[slot][identifier] = instructions
    assert [len(variants) for variants in by_role.values()] == [3, 4, 3, 2]
    assert all(len(set(variants.values())) == len(variants) for variants in by_role.values())
    reviewed = next(params for params in CONFIGURATIONS if ARCHITECTURES[params["root"]]["root"] == "reviewed")
    first = portfolio.registry.build(NewsTopic, optuna.trial.FixedTrial(reviewed))
    second = portfolio.registry.build(NewsTopic, optuna.trial.FixedTrial(reviewed))
    assert first.evidence.predict is not second.evidence.predict
    assert first.decision.predict is not second.decision.predict
    assert first.verification.predict is not second.verification.predict
    first.evidence.predict.demos.append(dspy.Example(context="demonstration", question="q", notes="n"))
    assert second.evidence.predict.demos == []


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_native_samplers_select_only_valid_catalog_configurations(sampler_type):
    portfolio = build_comparison()
    valid = {json.dumps(params, sort_keys=True) for params in CONFIGURATIONS}
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=9))

    def objective(trial):
        program = portfolio.registry.build(NewsTopic, trial)
        assert json.dumps(trial.params, sort_keys=True) in valid
        # This offline objective checks space mechanics; it is not a task-quality score.
        return float(len(program.named_predictors()))

    study.optimize(objective, n_trials=15)
    assert len(study.trials) == 15
    assert all(json.dumps(trial.params, sort_keys=True) in valid for trial in study.trials)
    assert all(set(trial.user_attrs["construction"]) == {"root"} for trial in study.trials)
    replay = portfolio.registry.build(NewsTopic, optuna.trial.FixedTrial(study.best_params))
    assert len(replay.named_predictors()) == study.best_value


def test_native_serialization_preserves_selected_prompt_state(tmp_path):
    portfolio = build_comparison()
    params = CONFIGURATIONS[-1]
    program = portfolio.registry.build(NewsTopic, optuna.trial.FixedTrial(params))
    destination = tmp_path / "comparison"
    program.save(destination, save_program=True)
    loaded = dspy.load(destination, allow_pickle=True)
    assert type(loaded) is ReviewedRoot
    assert [predictor.signature.instructions for _, predictor in loaded.named_predictors()] == [
        predictor.signature.instructions for _, predictor in program.named_predictors()
    ]
    with dspy.context(lm=DummyLM(completions("reviewed")), adapter=dspy.JSONAdapter()):
        assert loaded(context="Synthetic news", question="Classify").answer == "science_technology"


def test_existing_five_configuration_recipe_remains_unchanged():
    original = recipe.build()
    assert [component.id for component in original.registry.candidates(NewsTopic)] == [
        "direct",
        "decomposed",
        "reviewed",
    ]
    lower = [component for component in original.registry.components if component.signature is not NewsTopic]
    assert [component.id for component in lower] == ["event-focus", "entity-focus"]
    assert set(original.references) == {"direct", "decomposed", "reviewed"}
