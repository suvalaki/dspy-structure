"""Real classification portfolios materialize and pass intermediate native outputs."""

import json
import subprocess
import sys
from pathlib import Path

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

import dspy_structure_cookbook_ag_news.recipe as ag_news
import dspy_structure_cookbook_boolq.recipe as boolq
import dspy_structure_cookbook_sst2.recipe as sst2
from dspy_structure import get_default_registry, resolve_program
from dspy_structure.resolver import resolve

TASKS = {
    "sst2": (sst2, "negative"),
    "ag_news": (ag_news, "science_technology"),
    "boolq": (boolq, "no"),
}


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
    before = get_default_registry().snapshot()
    lm = DummyLM([])
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        recipe = TASKS[task][0].build()
        second = TASKS[task][0].build()
        assert recipe.registry is not second.registry
        assert set(recipe.references) == set(recipe.topology) == {"direct", "decomposed", "reviewed"}
        assert set(recipe.student.signature.input_fields) == {"context", "question"}
        assert set(recipe.student.signature.output_fields) == {"answer"}
        assert recipe.student.signature.fields["answer"].annotation is str
        roots = recipe.registry.find(recipe.student.signature)
        assert [component.id for component in roots] == ["direct", "decomposed", "reviewed"]
        lower = [component for component in recipe.registry.snapshot().components if component not in roots]
        assert len(lower) == 2
        assert lower[0].signature is lower[1].signature
        for parameters in recipe.references.values():
            resolution = resolve(
                recipe.student, recipe.registry.snapshot(), optuna.trial.FixedTrial(parameters), auto_discover=True
            )
            assert resolution.selections == parameters
            assert all(predictor.lm is None for _, predictor in resolution.program.named_predictors())
        assert recipe.student.demos == []
    assert lm.history == []
    assert get_default_registry().snapshot() == before


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("architecture,expected_calls", [("direct", 1), ("decomposed", 2), ("reviewed", 3)])
def test_reference_architectures_use_native_predictions_and_forward_their_evidence(task, architecture, expected_calls):
    recipe = TASKS[task][0].build()
    program = resolve_program(recipe.student, params=recipe.references[architecture], registry=recipe.registry)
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
    contract = recipe.registry.get(initial).signature
    alternate = next(component.id for component in recipe.registry.find(contract) if component.id != initial)
    prompts = []
    for implementation_id in (initial, alternate):
        params = {**reference, child_parameter: implementation_id}
        program = resolve_program(recipe.student, params=params, registry=recipe.registry)
        child_attribute = child_parameter.rsplit(".a:", 1)[1]
        assert type(getattr(program, child_attribute)) is recipe.registry.get(implementation_id).factory
        lm = DummyLM(responses(task, "decomposed"))
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
            assert program(context="context", question="question").answer == TASKS[task][1]
        prompts.append(lm.history[0]["messages"][0]["content"])
    assert prompts[0] != prompts[1]
    assert reference[child_parameter] == initial


def test_classification_builds_do_not_require_importing_the_optional_datasets_package():
    code = (
        "import sys; import dspy_structure_cookbook_sst2.recipe as sst2; import dspy_structure_cookbook_ag_news.recipe as ag_news; import dspy_structure_cookbook_boolq.recipe as boolq; "
        "[module.build() for module in (sst2, ag_news, boolq)]; "
        "assert 'datasets' not in sys.modules; print('optional datasets remained unloaded')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == "optional datasets remained unloaded"
