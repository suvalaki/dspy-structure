"""Multilevel typed extraction, conditional search, replay and native deployment."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Generic, TypeVar

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

from dspy_structure import (
    ComponentRegistry,
    ComponentSpec,
    DecisionSampler,
    ModuleChoice,
    ScoringResult,
    StructuralOptimizer,
    TypedModule,
)
from dspy_structure.discovery import discover_contracts, get_contract
from dspy_structure.errors import LegacyAPIWarning
from dspy_structure.resolver import resolve
from examples.offline_provider import offline_decision_lm


class ReportSignature(dspy.Signature):
    document: str = dspy.InputField()
    report: str = dspy.OutputField()


class ExtractionSignature(dspy.Signature):
    document: str = dspy.InputField()
    facts: list[str] = dspy.OutputField()


class TokenizationSignature(dspy.Signature):
    document: str = dspy.InputField()
    tokens: list[str] = dspy.OutputField()


class NormalizationSignature(dspy.Signature):
    token: str = dspy.InputField()
    normalized: str = dspy.OutputField()


class OriginalNormalizer(TypedModule[NormalizationSignature]):
    def forward(self, token):
        raise AssertionError("The original normalizer must be replaced before execution")


class OriginalTokenizer(TypedModule[TokenizationSignature]):
    def forward(self, document):
        raise AssertionError("The original tokenizer must be replaced before execution")


class OriginalExtraction(TypedModule[ExtractionSignature]):
    def forward(self, document):
        raise AssertionError("The original extractor must be replaced before execution")


class KeepToken(TypedModule[NormalizationSignature]):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, token):
        self.seen.append(token)
        return dspy.Prediction(normalized=token.strip())


class LowerToken(KeepToken):
    def forward(self, token):
        self.seen.append(token)
        return dspy.Prediction(normalized=token.strip().lower())


class Words(TypedModule[TokenizationSignature]):
    def __init__(self):
        super().__init__()
        self.normalizer = OriginalNormalizer()

    def forward(self, document):
        return dspy.Prediction(tokens=[self.normalizer(token=word).normalized for word in document.split()])


class Fields(TypedModule[TokenizationSignature]):
    def __init__(self):
        super().__init__()
        self.normalizer = dspy.Predict(NormalizationSignature)

    def forward(self, document):
        return dspy.Prediction(tokens=[self.normalizer(token=word).normalized for word in document.split(";")])


class ExtractAll(TypedModule[ExtractionSignature]):
    def __init__(self):
        super().__init__()
        self.tokenizer = OriginalTokenizer()

    def forward(self, document):
        return dspy.Prediction(facts=self.tokenizer(document=document).tokens)


class ExtractUnique(TypedModule[ExtractionSignature]):
    def __init__(self):
        super().__init__()
        self.tokenizer = dspy.Predict(TokenizationSignature)

    def forward(self, document):
        tokens = self.tokenizer(document=document).tokens
        return dspy.Prediction(facts=list(dict.fromkeys(tokens)))


class Report(TypedModule[ReportSignature]):
    def __init__(self):
        super().__init__()
        self.extractor = OriginalExtraction()
        self.forward_calls = 0

    def forward(self, document):
        self.forward_calls += 1
        return dspy.Prediction(report="|".join(self.extractor(document=document).facts))


def components(events):
    registry = ComponentRegistry()
    entries = [
        (ExtractionSignature, "all", ExtractAll),
        (ExtractionSignature, "unique", ExtractUnique),
        (TokenizationSignature, "words", Words),
        (TokenizationSignature, "fields", Fields),
        (NormalizationSignature, "keep", KeepToken),
        (NormalizationSignature, "lower", LowerToken),
    ]
    for signature, component_id, module_type in entries:

        def factory(component_id=component_id, module_type=module_type):
            events.append(component_id)
            return module_type()

        registry.register(signature, factory, id=component_id)
    return registry


def configuration(extraction="unique", tokenizer="words", normalizer="lower", path="root.a:extractor"):
    token_path = path + "::" + extraction + ".a:tokenizer"
    normal_path = token_path + "::" + tokenizer + ".a:normalizer"
    return {path: extraction, token_path: tokenizer, normal_path: normalizer}


def data():
    return [
        dspy.Example(document="A A B", report="a|b").with_inputs("document"),
        dspy.Example(document="C C D", report="c|d").with_inputs("document"),
    ]


def agreement(example, prediction):
    return float(example.report == prediction.report)


class InspectScoring:
    def __init__(self):
        self.calls = 0

    def estimate_metric_calls(self, context):
        return 1

    def score(self, program, context):
        self.calls += 1
        context.budget.consume()
        return ScoringResult(1.0)


def test_unregistered_typed_parent_and_extraction_child_have_exact_contracts():
    student = Report()
    assert get_contract(student) is ReportSignature
    assert get_contract(student.extractor) is ExtractionSignature
    assert discover_contracts(student, infer=True) == {
        id(student): ReportSignature,
        id(student.extractor): ExtractionSignature,
    }
    assert student.forward_calls == 0


@pytest.mark.parametrize("extraction", ["all", "unique"])
@pytest.mark.parametrize("tokenizer", ["words", "fields"])
@pytest.mark.parametrize("normalizer", ["keep", "lower"])
def test_every_active_level_is_selected_and_inactive_factories_never_run(extraction, tokenizer, normalizer):
    events = []
    registry = components(events)
    student = Report()
    params = configuration(extraction, tokenizer, normalizer)
    resolved = resolve(student, registry.snapshot(), optuna.trial.FixedTrial(params), auto_discover=True)
    assert resolved.selections == params
    assert events == [extraction, tokenizer, normalizer]
    assert len(resolved.selections) == 3
    expected = "a a b" if tokenizer == "fields" else ("a|a|b" if extraction == "all" else "a|b")
    if normalizer == "keep":
        expected = expected.upper()
    assert resolved.program(document="A A B").report == expected
    assert student.forward_calls == 0
    assert isinstance(student.extractor, OriginalExtraction)


def test_branch_qualified_names_are_stable_and_distinguish_selected_implementations():
    registry = components([])
    all_params = configuration(extraction="all")
    unique_params = configuration(extraction="unique")
    first = resolve(Report(), registry.snapshot(), optuna.trial.FixedTrial(all_params), auto_discover=True)
    repeated = resolve(Report(), registry.snapshot(), optuna.trial.FixedTrial(all_params), auto_discover=True)
    other = resolve(Report(), registry.snapshot(), optuna.trial.FixedTrial(unique_params), auto_discover=True)
    assert first.selections == repeated.selections == all_params
    assert other.selections == unique_params
    assert set(first.selections) & set(other.selections) == {"root.a:extractor"}


@pytest.mark.parametrize("alias", [True, False])
def test_aliases_share_instances_and_independent_typed_occurrences_remain_independent(alias):
    class PairReport(TypedModule[ReportSignature]):
        def __init__(self):
            super().__init__()
            self.first = OriginalExtraction()
            self.second = self.first if alias else OriginalExtraction()

        def forward(self, document):
            facts = self.first(document=document).facts + self.second(document=document).facts
            return dspy.Prediction(report="|".join(facts))

    events = []
    params = configuration(path="root.a:first")
    if not alias:
        params.update(configuration(path="root.a:second"))
    resolved = resolve(PairReport(), components(events).snapshot(), optuna.trial.FixedTrial(params), auto_discover=True)
    assert (resolved.program.first is resolved.program.second) is alias
    assert len(resolved.selections) == (3 if alias else 6)
    assert events == ["unique", "words", "lower"] * (1 if alias else 2)
    assert resolved.program(document="A A B").report == "a|b|a|b"
    assert resolved.occurrences["root.a:second"] == ("root.a:first" if alias else "root.a:second")
    if not alias:
        assert resolved.program.first.tokenizer.normalizer is not resolved.program.second.tokenizer.normalizer


@pytest.mark.parametrize("sampler_type", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_native_search_and_fixed_trial_replay_cover_three_typed_levels(sampler_type):
    events = []
    study = optuna.create_study(direction="maximize", sampler=sampler_type(seed=3))
    study.enqueue_trial(configuration())
    student = Report()
    optimizer = StructuralOptimizer(registry=components(events), metric=agreement, study=study, max_full_evals=2)
    winner = optimizer.compile(student, trainset=data())
    assert study.best_params == configuration()
    assert study.best_value == 100.0
    assert winner.forward_calls == len(data())
    assert len(winner.extractor.tokenizer.normalizer.seen) == 6
    assert student.forward_calls == 0
    assert isinstance(student.extractor, OriginalExtraction)
    consumed = optimizer.budget.used
    replay = optimizer.reconstruct(student, trial_number=study.best_trial.number)
    assert replay.forward_calls == 0
    assert replay.extractor.tokenizer.normalizer.seen == []
    assert replay(document="A A B").report == "a|b"
    assert optimizer.budget.used == consumed == 4


def test_semantic_provider_mock_selects_at_every_level_and_inference_has_no_selector():
    events = []
    with offline_decision_lm() as (lm, requests):
        sampler = DecisionSampler(lm=lm, seed=2)
        optimizer = StructuralOptimizer(
            registry=components(events), metric=agreement, sampler=sampler, max_full_evals=2, track_stats=True
        )
        winner = optimizer.compile(Report(), trainset=data())
        replay = optimizer.reconstruct(Report(), params=optimizer.study.best_params)
        count = len(requests)
    assert count == sampler.decision_calls == 6
    assert len(optimizer.study.best_params) == 3
    assert len(optimizer.study.best_trial.user_attrs["decision_probabilities"]) == 3
    assert winner(document="A A B").report == replay(document="A A B").report
    assert len(requests) == count
    assert sampler._session is None
    assert optimizer.budget.used == 4


def test_registered_typed_prototype_and_original_student_keep_optimized_state_isolated():
    registry = ComponentRegistry()
    prototype = ExtractUnique()
    prototype._compiled = True
    prototype.memo = ["optimized"]
    registry.register_module(ExtractionSignature, prototype, id="unique")
    registry.register(TokenizationSignature, Words, id="words")
    registry.register(NormalizationSignature, LowerToken, id="lower")
    student = Report()
    result = resolve(student, registry.snapshot(), optuna.trial.FixedTrial(configuration()), auto_discover=True).program
    assert result.extractor._compiled
    assert result.extractor.memo == ["optimized"]
    result.extractor.memo.append("trial-state")
    assert prototype.memo == ["optimized"]
    assert isinstance(prototype.tokenizer, dspy.Predict)
    assert isinstance(student.extractor, OriginalExtraction)
    assert result(document="A A B").report == "a|b"


@pytest.mark.parametrize("mode", ["spec", "automatic", "manual"])
def test_selected_typed_factory_mismatch_is_actionable_in_every_entry_point(mode):
    registry = ComponentRegistry()
    registry.register(ExtractionSignature, lambda: LowerToken(), id="mismatched")
    scoring = InspectScoring()
    optimizer = StructuralOptimizer(
        registry=registry, scoring=scoring, max_metric_calls=1, auto_discover=mode != "manual"
    )
    with pytest.raises(TypeError) as caught:
        if mode == "spec":
            ComponentSpec("mismatched", ExtractionSignature, LowerToken).instantiate()
        else:
            student = dspy.Predict(ExtractionSignature) if mode == "automatic" else ModuleChoice(ExtractionSignature)
            optimizer.compile(student, trainset=data())
    message = str(caught.value)
    assert "mismatched" in message
    assert "ExtractionSignature" in message
    assert "NormalizationSignature" in message
    assert scoring.calls == 0


def test_unbound_generic_preflight_never_constructs_candidates_evaluates_or_calls_provider():
    signature_type = TypeVar("signature_type", bound=dspy.Signature)

    class Unbound(TypedModule[signature_type], Generic[signature_type]):
        def forward(self, document):
            raise AssertionError("Unresolved generics must fail before forward")

    events = []
    scoring = InspectScoring()
    with offline_decision_lm() as (lm, requests):
        optimizer = StructuralOptimizer(
            registry=components(events), scoring=scoring, sampler=DecisionSampler(lm=lm), max_metric_calls=1
        )
        with pytest.raises(TypeError, match="concrete nominal DSPy signature"):
            optimizer.compile(Unbound(), trainset=data())
        assert requests == []
    assert events == []
    assert scoring.calls == 0
    assert optimizer.study is None
    assert optimizer.budget is None


@pytest.mark.parametrize("declaration", ["signature", "return", "attribute", "selected_return"])
def test_generic_contract_cannot_conflict_with_other_declaration_channels(declaration):
    if declaration == "signature":

        class Program(TypedModule[ExtractionSignature]):
            signature = TokenizationSignature

        program = Program()
    elif declaration in {"return", "selected_return"}:

        class Program(TypedModule[ExtractionSignature]):
            def forward(self, document) -> Annotated[dspy.Prediction, TokenizationSignature]:
                raise AssertionError("Conflicting generic and return metadata must not execute")

        program = Program()
    else:

        class Program(TypedModule[ReportSignature]):
            extractor: Annotated[dspy.Module, TokenizationSignature]

            def __init__(self):
                super().__init__()
                self.extractor = OriginalExtraction()

        program = Program()
    with pytest.warns(LegacyAPIWarning):
        with pytest.raises(ValueError, match=r"[Cc]onflict"):
            discover_contracts(
                program, infer=True, root_contract=ExtractionSignature if declaration == "selected_return" else None
            )


def test_registration_root_context_cannot_override_a_concrete_generic_contract():
    with pytest.raises((TypeError, ValueError), match=r"[Cc]onflict"):
        discover_contracts(OriginalExtraction(), infer=True, root_contract=TokenizationSignature)


def test_matching_generic_native_return_and_parent_declarations_are_accepted():
    class Matching(TypedModule[ExtractionSignature]):
        signature = ExtractionSignature

        def forward(self, document) -> Annotated[dspy.Prediction, ExtractionSignature]:
            raise AssertionError("Compatible explicit declarations must not execute forward")

    class Parent(TypedModule[ReportSignature]):
        extractor: Annotated[dspy.Module, ExtractionSignature]

        def __init__(self):
            super().__init__()
            self.extractor = Matching()

    program = Parent()
    with pytest.warns(LegacyAPIWarning):
        assert discover_contracts(program, infer=True) == {
            id(program): ReportSignature,
            id(program.extractor): ExtractionSignature,
        }
    with pytest.warns(LegacyAPIWarning):
        assert discover_contracts(program.extractor, infer=True, root_contract=ExtractionSignature) == {
            id(program.extractor): ExtractionSignature
        }


def test_native_copy_and_whole_program_save_keep_typed_structure_and_evaluated_state(tmp_path):
    program = resolve(
        Report(), components([]).snapshot(), optuna.trial.FixedTrial(configuration()), auto_discover=True
    ).program
    assert program(document="A A B").report == "a|b"
    copied = program.deepcopy()
    assert isinstance(copied, TypedModule)
    assert get_contract(copied) is ReportSignature
    copied.extractor.tokenizer.normalizer.seen.append("copy-only")
    assert "copy-only" not in program.extractor.tokenizer.normalizer.seen
    path = tmp_path / "typed-program"
    program.save(path, save_program=True)
    restored = dspy.load(path, allow_pickle=True)
    assert get_contract(restored) is ReportSignature
    assert restored.forward_calls == 1
    assert restored.extractor.tokenizer.normalizer.seen == ["A", "A", "B"]
    assert restored(document="A A B").report == "a|b"
    assert all(not isinstance(module, (ModuleChoice, DecisionSampler)) for _, module in restored.named_sub_modules())
    assert all(not isinstance(value, (ComponentRegistry, optuna.Study)) for value in vars(restored).values())


def test_fresh_process_typed_deployment_loads_without_search_or_application_imports(tmp_path):
    program = resolve(
        Report(), components([]).snapshot(), optuna.trial.FixedTrial(configuration()), auto_discover=True
    ).program
    assert program(document="A A B").report == "a|b"
    artifact = tmp_path / "deployment"
    # Native DSPy supports bundling application modules by value, avoiding a
    # deployment dependency on this test module or the optimizer used to build it.
    program.save(artifact, save_program=True, modules_to_serialize=[sys.modules[__name__]])
    script = """
import importlib.abc
import json
import sys
import dspy

class NoSearchImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("optuna", "tests", "dspy_structure.optimizer", "dspy_structure.sampler")
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError("Deployment imported search or application code: " + fullname)

sys.meta_path.insert(0, NoSearchImports())
program = dspy.load(sys.argv[1], allow_pickle=True)
from dspy_structure import TypedModule
assert isinstance(program, TypedModule)
saved_seen = list(program.extractor.tokenizer.normalizer.seen)
prediction = program(document="A A B")
assert not any(name == "optuna" or name.startswith(("optuna.", "tests.")) for name in sys.modules)
print(json.dumps({"report": prediction.report, "calls": program.forward_calls, "saved_seen": saved_seen}))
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
    assert json.loads(result.stdout) == {"report": "a|b", "calls": 2, "saved_seen": ["A", "A", "B"]}


def test_eligible_typed_child_in_custom_holder_fails_instead_of_escaping_selection():
    class Holder:
        def __init__(self):
            self.child = OriginalExtraction()

    class Hidden(TypedModule[ReportSignature]):
        def __init__(self):
            super().__init__()
            self.holder = Holder()

        def forward(self, document):
            raise AssertionError("Unsupported containers must fail before task execution")

    events = []
    scoring = InspectScoring()
    optimizer = StructuralOptimizer(registry=components(events), scoring=scoring, max_metric_calls=1)
    with pytest.raises(TypeError, match="unsupported container"):
        optimizer.compile(Hidden(), trainset=data())
    assert events == []
    assert scoring.calls == 0
    assert optimizer.budget.used == 0


def test_native_state_only_load_follows_typed_architecture_reconstruction(tmp_path):
    registry = ComponentRegistry()
    registry.register(ExtractionSignature, ExtractUnique, id="unique")
    registry.register(TokenizationSignature, Words, id="words")
    registry.register(NormalizationSignature, lambda: dspy.Predict(NormalizationSignature), id="native")
    params = configuration(normalizer="native")
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial(params)
    optimizer = StructuralOptimizer(registry=registry, scoring=InspectScoring(), study=study, max_metric_calls=1)
    program = optimizer.compile(Report(), trainset=data())
    normalizer = program.extractor.tokenizer.normalizer
    normalizer.demos = [dspy.Example(token="A", normalized="a")]
    path = tmp_path / "state.json"
    program.save(path)
    replayed = optimizer.reconstruct(Report(), params=params)
    assert replayed.extractor.tokenizer.normalizer.demos == []
    replayed.load(path)
    assert replayed.extractor.tokenizer.normalizer.demos == [example.toDict() for example in normalizer.demos]
    assert replayed.extractor.tokenizer.normalizer.demos is not normalizer.demos
    with dspy.context(lm=DummyLM([{"normalized": "a"}, {"normalized": "a"}, {"normalized": "b"}])):
        assert replayed(document="A A B").report == "a|b"
    assert optimizer.budget.used == 1
