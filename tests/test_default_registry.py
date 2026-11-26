"""Decorator-driven global portfolios with isolated tests and native deployment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import dspy
import optuna
import pytest

import dspy_structure.registry as registry_module
from dspy_structure import (
    ComponentRegistry,
    DecisionSampler,
    ProgramScoring,
    StructuralOptimizer,
    TypedModule,
    get_default_registry,
    register,
)
from dspy_structure.resolver import resolve
from examples.offline_provider import offline_decision_lm
from tests.test_typed_integration import (
    ExtractAll,
    ExtractionSignature,
    ExtractUnique,
    Fields,
    KeepToken,
    LowerToken,
    Report,
    Words,
    agreement,
    configuration,
    data,
)


@pytest.fixture(autouse=True)
def isolated_default_registry(monkeypatch):
    registry = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", registry)
    return registry


def install_portfolio(events):
    @register(id="all", description="Extract every normalized token.", metadata={"stage": "extraction"})
    class All(ExtractAll):
        def __init__(self):
            super().__init__()
            events.append("all")

    @register(id="unique")
    class Unique(ExtractUnique):
        def __init__(self):
            super().__init__()
            events.append("unique")

    @register(id="words")
    class WordTokens(Words):
        def __init__(self):
            super().__init__()
            events.append("words")

    @register(id="fields")
    class FieldTokens(Fields):
        def __init__(self):
            super().__init__()
            events.append("fields")

    @register(id="keep")
    class Keep(KeepToken):
        def __init__(self):
            super().__init__()
            events.append("keep")

    @register(id="lower")
    class Lower(LowerToken):
        def __init__(self):
            super().__init__()
            events.append("lower")

    return {"all": All, "unique": Unique, "words": WordTokens, "fields": FieldTokens, "keep": Keep, "lower": Lower}


def test_decorating_all_three_levels_preserves_classes_and_does_not_construct_candidates(isolated_default_registry):
    events = []
    classes = install_portfolio(events)
    assert events == []
    assert get_default_registry() is isolated_default_registry
    assert [spec.id for spec in get_default_registry().components] == list(classes)
    assert all(get_default_registry().get(component_id).factory is module for component_id, module in classes.items())
    assert get_default_registry().get("all").description == "Extract every normalized token."
    assert get_default_registry().get("all").metadata == {"stage": "extraction"}
    assert all(issubclass(module, TypedModule) for module in classes.values())


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_default_decorated_portfolio_compiles_and_replays_at_every_level(sampler_type):
    events = []
    classes = install_portfolio(events)
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=3))
    study.enqueue_trial(configuration())
    optimizer = StructuralOptimizer(metric=agreement, study=study, max_full_evals=1)
    original = Report()
    winner = optimizer.compile(original, trainset=data())
    assert optimizer.registry is get_default_registry()
    assert study.best_params == configuration()
    assert study.best_value == 100.0
    assert events == ["unique", "words", "lower"]
    assert type(winner.extractor) is classes["unique"]
    assert type(winner.extractor.tokenizer) is classes["words"]
    assert type(winner.extractor.tokenizer.normalizer) is classes["lower"]
    assert original.forward_calls == 0
    replay = optimizer.reconstruct(original, trial_number=study.best_trial.number)
    assert replay(document="A A B").report == "a|b"
    assert events == ["unique", "words", "lower"] * 2
    assert optimizer.budget.used == 2


@pytest.mark.parametrize("supply_none", [False, True])
def test_omitted_and_explicit_none_registry_bind_the_package_registry(supply_none):
    events = []
    install_portfolio(events)
    kwargs = {"registry": None} if supply_none else {}
    optimizer = StructuralOptimizer(metric=agreement, max_full_evals=1, **kwargs)
    assert optimizer.registry is get_default_registry()
    replay = optimizer.reconstruct(Report(), params=configuration())
    assert replay(document="A A B").report == "a|b"
    assert optimizer.study is None
    assert optimizer.budget is None
    assert events == ["unique", "words", "lower"]


def test_bare_decorator_uses_stable_qualified_id_and_retains_native_class_identity():
    events = []

    @register
    class Direct(TypedModule[ExtractionSignature]):
        def __init__(self):
            super().__init__()
            events.append("constructed")

        def forward(self, document):
            return dspy.Prediction(facts=[document])

    expected_id = Direct.__module__ + "." + Direct.__qualname__
    assert events == []
    assert get_default_registry().get(expected_id).factory is Direct
    optimizer = StructuralOptimizer(metric=agreement, max_full_evals=1)
    program = optimizer.reconstruct(Report(), params={"root.a:extractor": expected_id})
    assert type(program.extractor) is Direct
    assert program(document="exact").report == "exact"
    assert events == ["constructed"]


def test_registration_after_optimizer_construction_is_seen_by_compile():
    optimizer = StructuralOptimizer(metric=agreement, max_full_evals=1, seed=3)
    assert optimizer.registry.components == ()
    events = []
    install_portfolio(events)
    _ = optimizer.compile(Report(), trainset=data())
    assert len(optimizer.study.best_params) == 3
    assert len(events) == 3
    assert optimizer.registry is get_default_registry()


def test_semantic_sampler_uses_default_decorated_candidates_without_task_lm():
    events = []
    install_portfolio(events)
    with offline_decision_lm() as (lm, requests):
        sampler = DecisionSampler(lm=lm, seed=2)
        optimizer = StructuralOptimizer(metric=agreement, sampler=sampler, max_full_evals=2)
        winner = optimizer.compile(Report(), trainset=data())
        replay = optimizer.reconstruct(Report(), params=optimizer.study.best_params)
        count = len(requests)
    assert count == sampler.decision_calls == 6
    assert all(len(trial.params) == 3 for trial in optimizer.study.trials)
    assert winner(document="A A B").report == replay(document="A A B").report
    assert len(requests) == count
    assert sampler._session is None


def test_explicit_registry_is_isolated_and_never_merges_global_decorators():
    events = []
    install_portfolio(events)
    isolated = ComponentRegistry()

    @register(id="isolated", registry=isolated)
    class Isolated(TypedModule[ExtractionSignature]):
        def forward(self, document):
            return dspy.Prediction(facts=["explicit"])

    optimizer = StructuralOptimizer(registry=isolated, metric=agreement, max_full_evals=1)
    validation = [dspy.Example(document="A", report="explicit").with_inputs("document")]
    winner = optimizer.compile(Report(), trainset=validation)
    assert optimizer.registry is isolated
    assert optimizer.study.best_params == {"root.a:extractor": "isolated"}
    assert type(winner.extractor) is Isolated
    assert winner(document="A").report == "explicit"
    assert events == []
    assert len(get_default_registry().components) == 6
    assert [spec.id for spec in isolated.components] == ["isolated"]


def test_registration_during_scoring_cannot_change_the_active_snapshot():
    events = []
    install_portfolio(events)

    class RegisterDuringScoring:
        def __init__(self):
            self.calls = 0

        def estimate_metric_calls(self, context):
            return len(context.valset)

        def score(self, program, context):
            self.calls += 1
            if self.calls == 1:

                @register(id="later")
                class Later(ExtractUnique):
                    def __init__(self):
                        raise AssertionError("New registrations cannot join an active study portfolio")

            return ProgramScoring(agreement, num_threads=1).score(program, context)

    scoring = RegisterDuringScoring()
    optimizer = StructuralOptimizer(scoring=scoring, max_full_evals=2, seed=7)
    _ = optimizer.compile(Report(), trainset=data())
    assert scoring.calls == 2
    assert get_default_registry().get("later").id == "later"
    for trial in optimizer.study.trials:
        assert trial.distributions["root.a:extractor"].choices == ("all", "unique")
        assert "later" not in trial.params.values()
    assert len(events) == 6


def test_clearing_preserves_winner_public_snapshot_and_bound_optimizer_replay():
    events = []
    install_portfolio(events)
    registry = get_default_registry()
    snapshot = registry.snapshot()
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(configuration())
    optimizer = StructuralOptimizer(metric=agreement, study=study, max_full_evals=1)
    winner = optimizer.compile(Report(), trainset=data())
    registry.clear()
    assert get_default_registry() is registry
    assert registry.components == ()
    assert len(snapshot.components) == 6
    assert winner(document="A A B").report == "a|b"
    direct = resolve(Report(), snapshot, optuna.trial.FixedTrial(configuration()), auto_discover=True).program
    assert direct(document="A A B").report == "a|b"
    assert optimizer.reconstruct(Report(), params=configuration())(document="A A B").report == "a|b"
    fresh = StructuralOptimizer(metric=agreement, study=study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        fresh.reconstruct(Report(), params=configuration())
    for spec in snapshot.components:
        registry.register(
            spec.signature, spec.factory, id=spec.id, description=spec.description, metadata=spec.metadata
        )
    assert optimizer.reconstruct(Report(), params=configuration())(document="A A B").report == "a|b"


def test_changed_global_portfolio_is_rejected_when_resuming_a_study():
    events = []
    install_portfolio(events)
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(configuration())
    first = StructuralOptimizer(metric=agreement, study=study, max_full_evals=1)
    first.compile(Report(), trainset=data())

    @register(id="third")
    class Third(ExtractAll):
        pass

    second = StructuralOptimizer(metric=agreement, study=study, max_full_evals=1)
    with pytest.raises(ValueError, match="incompatible"):
        second.compile(Report(), trainset=data())
    assert events == ["unique", "words", "lower"]
    assert len(study.trials) == 1


def test_loading_decorated_program_does_not_rerun_registration_or_wrap_execution(tmp_path):
    events = []
    classes = install_portfolio(events)
    optimizer = StructuralOptimizer(metric=agreement, max_full_evals=1)
    program = optimizer.reconstruct(Report(), params=configuration())
    assert type(program.extractor) is classes["unique"]
    assert program(document="A A B").report == "a|b"
    artifact = tmp_path / "decorated-program"
    program.save(
        artifact,
        save_program=True,
        modules_to_serialize=[sys.modules[__name__], sys.modules["tests.test_typed_integration"]],
    )
    get_default_registry().clear()
    loaded = dspy.load(artifact, allow_pickle=True)
    assert loaded(document="A A B").report == "a|b"
    assert get_default_registry().components == ()
    assert events == ["unique", "words", "lower"]
    script = """
import importlib.abc
import json
import sys
import dspy
from dspy_structure import TypedModule, get_default_registry

class NoSearchImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("optuna", "tests", "dspy_structure.optimizer", "dspy_structure.sampler")
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError("Deployment imported search or application code: " + fullname)

sys.meta_path.insert(0, NoSearchImports())
assert get_default_registry().components == ()
program = dspy.load(sys.argv[1], allow_pickle=True)
assert isinstance(program, TypedModule)
assert get_default_registry().components == ()
answer = program(document="A A B").report
assert get_default_registry().components == ()
assert not any(name == "optuna" or name.startswith("optuna.") for name in sys.modules)
print(json.dumps({"report": answer, "registered": len(get_default_registry().components)}))
"""
    source = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-c", script, str(artifact)],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(source)),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {"report": "a|b", "registered": 0}
