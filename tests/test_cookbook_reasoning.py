"""Offline native DSPy execution of the GSM8K and SQuAD structural recipes."""

import importlib
import json

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

from dspy_structure import StructuralOptimizer, get_default_registry, resolve_program


@pytest.fixture(params=["gsm8k", "squad"])
def recipe(request):
    module = importlib.import_module("dspy_structure_cookbook_" + request.param + ".recipe")
    return module.build()


def example_for(name):
    if name == "gsm8k":
        context, question, answer = "", "There are six bags with seven apples each. How many apples are there?", "42"
    else:
        context = "Ada Lovelace wrote notes about the Analytical Engine in 1843."
        question, answer = "Who wrote notes about the Analytical Engine?", "Ada Lovelace"
    return dspy.Example(
        context=context,
        question=question,
        answer=answer,
        gold_answers=[answer],
        private_gold_note="never-pass-this-gold-note-to-the-model",
    ).with_inputs("context", "question")


def scripted_outputs(name, reference, *, reasoning=False, wrong=False):
    answer = example_for(name).answer
    if reference == "direct":
        return [{"answer": "wrong answer" if wrong else answer}]
    if reference == "decomposed":
        intermediate = (
            {"notes": "Multiply six by seven."} if name == "gsm8k" else {"evidence": "Ada Lovelace wrote notes."}
        )
        outputs = [intermediate, {"answer": answer}]
    else:
        outputs = [
            {"draft": "40" if name == "gsm8k" else "Charles Babbage"},
            {"notes": "Six times seven is forty-two." if name == "gsm8k" else "The passage names Ada Lovelace."},
            {"answer": answer},
        ]
    if reasoning:
        return [{"reasoning": "Use the given information concisely.", **output} for output in outputs]
    return outputs


def test_recipe_builds_an_isolated_three_root_portfolio_with_two_choices_at_every_child_contract(recipe):
    global_before = get_default_registry().components
    rebuilt = importlib.import_module("dspy_structure_cookbook_" + recipe.name + ".recipe").build()
    assert get_default_registry().components == global_before
    assert recipe.registry is not rebuilt.registry
    assert type(recipe.student) is dspy.Predict
    assert set(recipe.student.signature.input_fields) == {"context", "question"}
    assert set(recipe.student.signature.output_fields) == {"answer"}
    assert recipe.student.signature.output_fields["answer"].annotation is str
    roots = recipe.registry.find(recipe.student.signature)
    assert [spec.id for spec in roots] == ["direct", "decomposed", "reviewed"]
    assert set(recipe.references) == set(recipe.topology) == {"direct", "decomposed", "reviewed"}
    assert [len(recipe.references[name]) for name in ("direct", "decomposed", "reviewed")] == [1, 3, 4]
    child_contracts = {
        spec.signature for spec in recipe.registry.components if spec.signature is not recipe.student.signature
    }
    assert len(child_contracts) == 5
    assert all(len(recipe.registry.find(signature)) == 2 for signature in child_contracts)
    assert len(recipe.registry.components) == 13


@pytest.mark.parametrize("reference,expected_calls", [("direct", 1), ("decomposed", 2), ("reviewed", 3)])
def test_complete_reference_recipes_run_native_prediction_flow_with_exactly_one_two_or_three_calls(
    recipe, reference, expected_calls
):
    program = resolve_program(recipe.student, params=recipe.references[reference], registry=recipe.registry)
    example = example_for(recipe.name)
    lm = DummyLM(scripted_outputs(recipe.name, reference))
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        prediction = program(**example.inputs())

    assert prediction.toDict() == {"answer": example.answer}
    assert isinstance(prediction.answer, str)
    assert recipe.metric(example, prediction) == 1.0
    assert len(lm.history) == expected_calls
    assert len(program.predictors()) == expected_calls
    assert recipe.student.demos == []
    assert recipe.student.lm is None
    history = json.dumps(lm.history, default=str)
    assert example.private_gold_note not in history
    assert "gold_answers" not in history
    assert set(example.inputs()) == {"context", "question"}
    if reference == "decomposed":
        stage_input = json.dumps(lm.history[1]["messages"])
        assert ("Multiply six by seven." if recipe.name == "gsm8k" else "Ada Lovelace wrote notes.") in stage_input
    if reference == "reviewed":
        draft = "40" if recipe.name == "gsm8k" else "Charles Babbage"
        critique = "Six times seven is forty-two." if recipe.name == "gsm8k" else "The passage names Ada Lovelace."
        assert draft in json.dumps(lm.history[1]["messages"])
        final_input = json.dumps(lm.history[2]["messages"])
        assert draft in final_input
        assert critique in final_input


@pytest.mark.parametrize("reference,expected_calls", [("decomposed", 2), ("reviewed", 3)])
def test_reasoned_child_choices_use_native_chain_of_thought_without_changing_the_public_answer_contract(
    recipe, reference, expected_calls
):
    params = {
        path: component_id if path == "root" else component_id.rsplit("-", 1)[0] + "-reasoned"
        for path, component_id in recipe.references[reference].items()
    }
    program = resolve_program(recipe.student, params=params, registry=recipe.registry)
    example = example_for(recipe.name)
    lm = DummyLM(scripted_outputs(recipe.name, reference, reasoning=True))
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        prediction = program(**example.inputs())
    assert prediction.toDict() == {"answer": example.answer}
    assert len(lm.history) == expected_calls
    assert all("reasoning" in predictor.signature.output_fields for predictor in program.predictors())


def test_reference_native_copy_preserves_the_pipeline_without_mutating_student_or_other_copy(recipe):
    program = resolve_program(recipe.student, params=recipe.references["decomposed"], registry=recipe.registry)
    copied = program.deepcopy()
    first_copy_predictor = copied.predictors()[0]
    first_copy_predictor.demos.append(dspy.Example(context="demo", question="demo", notes="demo", evidence="demo"))
    assert program.predictors()[0].demos == []
    assert recipe.student.demos == []
    lm = DummyLM(scripted_outputs(recipe.name, "decomposed") * 2)
    example = example_for(recipe.name)
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        assert copied(**example.inputs()).answer == example.answer
        assert program(**example.inputs()).answer == example.answer
    assert len(lm.history) == 4
    assert copied.predictors()[0] is not program.predictors()[0]


@pytest.mark.parametrize("sampler_class", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_native_optimizer_evaluates_all_three_real_conditional_trees_with_dummy_task_model(recipe, sampler_class):
    study = optuna.create_study(direction="maximize", sampler=sampler_class(seed=3))
    for params in recipe.references.values():
        study.enqueue_trial(params)
    optimizer = StructuralOptimizer(
        registry=recipe.registry, metric=recipe.metric, study=study, max_full_evals=3, num_threads=1
    )
    outputs = (
        scripted_outputs(recipe.name, "direct", wrong=True)
        + scripted_outputs(recipe.name, "decomposed")
        + scripted_outputs(recipe.name, "reviewed")
    )
    lm = DummyLM(outputs)
    example = example_for(recipe.name)
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        winner = optimizer.compile(recipe.student, valset=[example])
    assert [trial.params for trial in study.trials] == list(recipe.references.values())
    assert [trial.value for trial in study.trials] == [0.0, 100.0, 100.0]
    assert study.best_params == recipe.references["decomposed"]
    assert len(lm.history) == 6
    assert optimizer.budget.used == 3
    assert len(winner.predictors()) == 2
    assert len(recipe.student.demos) == 0
    replay = optimizer.reconstruct(recipe.student, trial_number=study.best_trial.number)
    replay_lm = DummyLM(scripted_outputs(recipe.name, "decomposed"))
    with dspy.context(lm=replay_lm, adapter=dspy.JSONAdapter()):
        assert replay(**example.inputs()).answer == example.answer
    assert len(replay_lm.history) == 2
