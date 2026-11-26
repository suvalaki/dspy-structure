"""Native deployment, reconstruction and subsequent DSPy prompt optimization."""

import json
import os
import subprocess
import sys

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

from dspy_structure.choice import ModuleChoice
from dspy_structure.optimizer import StructuralOptimizer
from dspy_structure.registry import ComponentRegistry
from dspy_structure.sampler import DecisionSampler
from tests.test_registry import Contract
from tests.test_upstream_decision import install_provider_response, provider_lm


def make_constant(answer):
    # A local native class is serialized by cloudpickle by value. Deployment can
    # then run with only DSPy installed, without importing this test/application.
    class Constant(dspy.Module):
        def __init__(self, answer):
            super().__init__()
            self.answer = answer

        def forward(self, **kwargs):
            return dspy.Prediction(answer=self.answer)

    return Constant(answer)


def examples():
    return [dspy.Example(text="sample", answer="yes").with_inputs("text")]


def agreement(example, prediction, trace=None):
    return float(example.answer == prediction.answer)


def constant_registry():
    registry = ComponentRegistry()
    registry.register(Contract, lambda: make_constant("no"), id="a")
    registry.register(Contract, lambda: make_constant("yes"), id="b")
    return registry


def assert_no_search_objects(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen or isinstance(value, (str, int, float, bool, bytes, type(None), type)):
        return
    seen.add(id(value))
    assert not type(value).__module__.startswith(("optuna", "dspy_structure"))
    if isinstance(value, dict):
        children = list(value.keys()) + list(value.values())
    elif isinstance(value, (list, tuple, set)):
        children = value
    elif hasattr(value, "__dict__"):
        children = vars(value).values()
    else:
        children = ()
    for child in children:
        assert_no_search_objects(child, seen)


def test_semantic_winner_infers_after_selector_closed_and_fresh_process_load(monkeypatch, tmp_path):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 1.0})
    decision_lm = provider_lm("jev")
    sampler = DecisionSampler(lm=decision_lm, seed=1)
    optimizer = StructuralOptimizer(
        registry=constant_registry(),
        metric=agreement,
        sampler=sampler,
        max_full_evals=1,
        track_stats=True,
    )
    try:
        winner = optimizer.compile(ModuleChoice(Contract), trainset=examples())
    finally:
        decision_lm.close()
    assert len(requests) == 1
    assert winner(text="sample").answer == "yes"
    assert len(requests) == 1
    assert sampler._session is None and sampler._catalog == {}
    assert_no_search_objects(winner)
    artifact = tmp_path / "native_program"
    winner.save(artifact, save_program=True)
    assert dspy.load(artifact, allow_pickle=True)(text="sample").answer == "yes"
    script = """
import importlib.abc
import json
import sys
import dspy

class DeploymentImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("optuna", "dspy_structure", "tests")):
            raise AssertionError("Inference attempted a search/application import: " + fullname)

sys.meta_path.insert(0, DeploymentImports())
program = dspy.load(sys.argv[1], allow_pickle=True)
assert not any(name.startswith(("optuna", "dspy_structure")) for name in sys.modules)
print(json.dumps({"answer": program(text="sample").answer}))
"""
    environment = dict(os.environ, PYTHONPATH="")
    loaded = subprocess.run(
        [sys.executable, "-c", script, str(artifact)],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert json.loads(loaded.stdout) == {"answer": "yes"}


def test_native_state_only_load_after_fixed_trial_reconstruction(tmp_path):
    prototype = dspy.Predict(Contract.with_instructions("Preserve these instructions."))
    prototype.demos = [dspy.Example(text="old", answer="yes")]
    registry = ComponentRegistry()
    registry.register_module(Contract, prototype, id="predict")
    optimizer = StructuralOptimizer(registry=registry, metric=agreement, max_full_evals=1)
    with dspy.context(lm=DummyLM({"sample": {"answer": "yes"}})):
        winner = optimizer.compile(ModuleChoice(Contract), trainset=examples())
        winner.demos.append(dspy.Example(text="new", answer="yes"))
        winner.save(tmp_path / "state.json")
        replayed = optimizer.reconstruct(ModuleChoice(Contract), trial_number=optimizer.study.best_trial.number)
        assert len(replayed.demos) == 1
        replayed.load(tmp_path / "state.json")
        assert len(replayed.demos) == 2
        assert replayed.signature.instructions == "Preserve these instructions."
        assert replayed(text="sample").answer == "yes"
    assert len(prototype.demos) == 1


def test_resolved_native_predictor_accepts_subsequent_bootstrapfewshot():
    registry = ComponentRegistry()
    registry.register(Contract, lambda: dspy.Predict(Contract), id="predict")
    optimizer = StructuralOptimizer(registry=registry, metric=agreement, max_full_evals=1)
    data = examples()
    with dspy.context(lm=DummyLM({"sample": {"answer": "yes"}})):
        winner = optimizer.compile(ModuleChoice(Contract), trainset=data)
        assert not winner._compiled
        prompt_optimized = dspy.BootstrapFewShot(
            metric=agreement,
            max_bootstrapped_demos=1,
            max_labeled_demos=0,
        ).compile(winner, trainset=data)
        assert prompt_optimized._compiled
        assert len(prompt_optimized.demos) == 1
        assert prompt_optimized(text="sample").answer == "yes"
        assert winner.demos == []


def test_precompiled_registered_predictor_state_survives_compilation_and_replay():
    prototype = dspy.Predict(Contract)
    prototype._compiled = True
    prototype.demos = [dspy.Example(text="sample", answer="yes")]
    registry = ComponentRegistry()
    registry.register_module(Contract, prototype, id="compiled")
    optimizer = StructuralOptimizer(registry=registry, metric=agreement, max_full_evals=1)
    with dspy.context(lm=DummyLM({"sample": {"answer": "yes"}})):
        winner = optimizer.compile(ModuleChoice(Contract), trainset=examples())
    assert winner._compiled
    assert len(winner.demos) == 1
    replayed = optimizer.reconstruct(ModuleChoice(Contract), params={"root": "compiled"})
    assert replayed._compiled
    assert replayed.demos == prototype.demos
    assert replayed.demos is not prototype.demos


@pytest.fixture
def compiled_optimizer():
    registry = constant_registry()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=1))
    study.enqueue_trial({"root": "b"})
    optimizer = StructuralOptimizer(registry=registry, metric=agreement, study=study, max_full_evals=1)
    student = ModuleChoice(Contract)
    optimizer.compile(student, trainset=examples())
    return optimizer, student


def test_reconstruct_uses_exact_native_trial_without_scoring(compiled_optimizer):
    optimizer, student = compiled_optimizer
    used = optimizer.budget.used
    by_number = optimizer.reconstruct(student, trial_number=optimizer.study.best_trial.number)
    by_params = optimizer.reconstruct(student, params={"root": "b"})
    assert by_number(text="sample").answer == by_params(text="sample").answer == "yes"
    assert by_number is not by_params
    assert optimizer.budget.used == used
    assert len(optimizer.study.trials) == 1


@pytest.mark.parametrize("params", [{}, {"root": "missing"}, {"root": "b", "root::a.a:child": "b"}])
def test_reconstruct_rejects_missing_invalid_extra_inactive_params(compiled_optimizer, params):
    optimizer, student = compiled_optimizer
    with pytest.raises((ValueError, KeyError)):
        optimizer.reconstruct(student, params=params)


def test_reconstruct_requires_exactly_one_source_and_existing_trial(compiled_optimizer):
    optimizer, student = compiled_optimizer
    with pytest.raises(ValueError):
        optimizer.reconstruct(student)
    with pytest.raises(ValueError):
        optimizer.reconstruct(student, params={"root": "b"}, trial_number=0)
    with pytest.raises(ValueError):
        optimizer.reconstruct(student, trial_number=99)
