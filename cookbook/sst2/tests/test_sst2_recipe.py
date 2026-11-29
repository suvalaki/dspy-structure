"""Real classification portfolios materialize and pass intermediate native outputs."""

import json
import subprocess
import sys

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

import dspy_structure_cookbook_sst2.recipe as recipe_module
from dspy_structure import TypedModule

TASKS = {"sst2": (recipe_module, "negative")}


def responses(task, architecture):
    answer = TASKS[task][1]
    if architecture == "direct":
        return [{"answer": answer}]
    if architecture == "decomposed":
        return [{"notes": "INTERMEDIATE_EVIDENCE"}, {"answer": answer}]
    if task == "ag_news":
        return [{"notes": "INTERMEDIATE_EVIDENCE"}, {"answer": "business"}, {"answer": answer}]
    return [{"notes": "FIRST_PERSPECTIVE"}, {"notes": "SECOND_PERSPECTIVE"}, {"answer": answer}]


@pytest.mark.parametrize("task", TASKS)
def test_build_creates_an_isolated_hierarchical_portfolio_without_model_calls(task):
    lm = DummyLM([])
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        recipe = TASKS[task][0].build()
        second = TASKS[task][0].build()
        assert recipe.registry is not second.registry
        assert set(recipe.references) == set(recipe.topology) == {"direct", "decomposed", "reviewed"}
        assert set(recipe.root_signature.input_fields) == {"context", "question"}
        assert set(recipe.root_signature.output_fields) == {"answer"}
        assert recipe.root_signature.fields["answer"].annotation is str
        roots = recipe.registry.candidates(recipe.root_signature)
        assert [component.id for component in roots] == ["direct", "decomposed", "reviewed"]
        lower = [component for component in recipe.registry.components if component not in roots]
        assert len(lower) == 2
        assert lower[0].signature is lower[1].signature
        for parameters in recipe.references.values():
            trial = optuna.trial.FixedTrial(parameters)
            program = recipe.registry.build(recipe.root_signature, trial)
            assert trial.params == parameters
            assert all(predictor.lm is None for _, predictor in program.named_predictors())
    assert lm.history == []


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("architecture,expected_calls", [("direct", 1), ("decomposed", 2), ("reviewed", 3)])
def test_reference_architectures_use_native_predictions_and_forward_their_evidence(task, architecture, expected_calls):
    recipe = TASKS[task][0].build()
    program = recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(recipe.references[architecture]))
    lm = DummyLM(responses(task, architecture))
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        prediction = program(context="CONTEXT_ONLY_SENTINEL", question="QUESTION_ONLY_SENTINEL")
    assert prediction.answer == TASKS[task][1]
    assert len(lm.history) == expected_calls
    for entry in lm.history:
        prompt = json.dumps(entry["messages"])
        assert "CONTEXT_ONLY_SENTINEL" in prompt
        assert "QUESTION_ONLY_SENTINEL" in prompt
    last_input = lm.history[-1]["messages"][-1]["content"]
    if architecture == "decomposed":
        assert "INTERMEDIATE_EVIDENCE" in last_input
    elif architecture == "reviewed":
        if task == "ag_news":
            assert "INTERMEDIATE_EVIDENCE" in last_input
            assert "business" in last_input  # The verifier receives and may overturn the draft.
        else:
            assert "FIRST_PERSPECTIVE" in last_input
            assert "SECOND_PERSPECTIVE" in last_input
    example = dspy.Example(answer=TASKS[task][1], gold_answers=[TASKS[task][1]])
    assert recipe.metric(example, prediction) == 1.0


@pytest.mark.parametrize("task", TASKS)
def test_lower_choice_can_switch_implementation_without_changing_the_root_contract(task):
    recipe = TASKS[task][0].build()
    reference = recipe.references["decomposed"]
    child_parameter = next(name for name in reference if name != "root")
    initial = reference[child_parameter]
    contract = next(component.signature for component in recipe.registry.components if component.id == initial)
    alternate = next(component.id for component in recipe.registry.candidates(contract) if component.id != initial)
    prompts = []
    for implementation_id in (initial, alternate):
        params = {**reference, child_parameter: implementation_id}
        program = recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
        child_attribute = child_parameter.rsplit(".a:", 1)[1]
        assert isinstance(getattr(program, child_attribute), TypedModule)
        lm = DummyLM(responses(task, "decomposed"))
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
            assert program(context="context", question="question").answer == TASKS[task][1]
        prompts.append(lm.history[0]["messages"][0]["content"])
    assert prompts[0] != prompts[1]
    assert reference[child_parameter] == initial


def test_build_does_not_require_importing_the_optional_datasets_package(tmp_path):
    code = "import sys; from dspy_structure_cookbook_sst2 import build; build(); assert 'datasets' not in sys.modules; print('optional datasets remained unloaded')"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == "optional datasets remained unloaded"


def test_reference_maps_match_registered_classes_and_declared_child_slots():
    recipe = recipe_module.build()
    for params in recipe.references.values():
        root = next(
            component
            for component in recipe.registry.candidates(recipe.root_signature)
            if component.id == params["root"]
        )
        program = recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
        assert type(program) is root.implementation
        assert set(root.children) == {path.rsplit(".a:", 1)[1] for path in params if path != "root"}
        for slot, signature in root.children.items():
            selected = params[f"root::{root.id}.a:{slot}"]
            component = next(item for item in recipe.registry.candidates(signature) if item.id == selected)
            assert type(getattr(program, slot)) is component.implementation


def test_equal_child_implementation_ids_construct_independent_strategy_instances():
    recipe = recipe_module.build()
    params = dict(recipe.references["reviewed"])
    params["root::reviewed.a:polarity"] = "polarity-cues"
    params["root::reviewed.a:contrast"] = "polarity-cues"
    program = recipe.registry.build(recipe.root_signature, optuna.trial.FixedTrial(params))
    assert type(program.polarity) is type(program.contrast)
    assert program.polarity is not program.contrast
    assert program.polarity.predict is not program.contrast.predict
