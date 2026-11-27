"""Scoped defaults capture native construction recipes for later optimization."""

import dspy
import optuna
import pytest

import dspy_structure.registry as registry_module
from dspy_structure import (
    ComponentRegistry,
    StructuralOptimizer,
    TypedModule,
    configure,
    constructor_defaults,
    get_default_registry,
    register,
    registry_scope,
    resolve_program,
)


class WordLimit(dspy.Signature):
    text: str = dspy.InputField()
    words: list[str] = dspy.OutputField()


class TwoLimits(dspy.Signature):
    text: str = dspy.InputField()
    short: list[str] = dspy.OutputField()
    long: list[str] = dspy.OutputField()


class LimitedWords(TypedModule[WordLimit]):
    def __init__(self, limit, *, marker="ordinary", events=None):
        super().__init__()
        self.limit = limit
        self.marker = marker
        self.calls = 0
        if events is not None:
            events.append((type(self).__name__, limit, marker))

    def forward(self, text):
        self.calls += 1
        return dspy.Prediction(words=text.split()[: self.limit])


class ReversedWords(LimitedWords):
    def forward(self, text):
        self.calls += 1
        return dspy.Prediction(words=text.split()[::-1][: self.limit])


class Summaries(TypedModule[TwoLimits]):
    def __init__(self, short, long):
        super().__init__()
        self.short = short
        self.long = long
        self.seen = []

    def forward(self, text):
        self.seen.append(text)
        return dspy.Prediction(short=self.short(text=text).words, long=self.long(text=text).words)


@pytest.fixture(autouse=True)
def isolated_package_registry(monkeypatch):
    registry = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", registry)
    return registry


def install_portfolio(events, *, both=True, registry=None):
    register(LimitedWords, id="words", registry=registry, init_kwargs={"events": events})
    if both:
        register(ReversedWords, id="reversed", registry=registry, init_kwargs={"events": events})


def summary_metric(example, prediction):
    return float((example.short, example.long) == (prediction.short, prediction.long))


def word_metric(example, prediction):
    return float(example.words == prediction.words)


def summary_data():
    return [
        dspy.Example(text=text, short=text.split()[:2], long=text.split()[:4]).with_inputs("text")
        for text in ("a b c d e", "one two three four five")
    ]


@pytest.mark.parametrize("sampler_class", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_optimizer_captures_scoped_registry_and_native_occurrence_defaults_for_use_after_exit(
    isolated_package_registry, sampler_class
):
    events = []
    study = optuna.create_study(direction="maximize", sampler=sampler_class(seed=6))
    parameters = {"root.a:short": "words", "root.a:long": "words"}
    study.enqueue_trial(parameters)
    previous_lm, previous_adapter = dspy.settings.lm, dspy.settings.adapter
    with registry_scope() as portfolio:
        install_portfolio(events)
        with constructor_defaults(init_kwargs={"limit": 2, "marker": "outer"}):
            short = configure(dspy.Predict(WordLimit))
            with constructor_defaults(init_kwargs={"limit": 4, "marker": "inner"}):
                long = configure(dspy.Predict(WordLimit))
            original = Summaries(short, long)
            optimizer = StructuralOptimizer(metric=summary_metric, study=study, max_full_evals=1, num_threads=1)
        assert events == []
        assert get_default_registry() is portfolio
    assert get_default_registry() is isolated_package_registry
    assert isolated_package_registry.components == ()
    assert optimizer.registry is portfolio
    assert dspy.settings.lm is previous_lm
    assert dspy.settings.adapter is previous_adapter

    # New ambient defaults cannot rewrite settings captured on these nodes.
    with constructor_defaults(init_kwargs={"limit": 99, "marker": "later"}):
        winner = optimizer.compile(original, valset=summary_data())
    assert study.best_value == 100.0
    assert study.best_params == parameters
    assert optimizer.budget.used == 2
    assert events == [("LimitedWords", 2, "outer"), ("LimitedWords", 4, "inner")]
    assert winner.short.limit == 2
    assert winner.long.limit == 4
    assert winner.short.marker == "outer"
    assert winner.long.marker == "inner"
    assert original.seen == []
    assert type(original.short) is type(original.long) is dspy.Predict

    replay = optimizer.reconstruct(original, trial_number=study.best_trial.number)
    assert replay(text="a b c d e").toDict() == {"short": ["a", "b"], "long": ["a", "b", "c", "d"]}
    resumed = StructuralOptimizer(registry=portfolio, metric=summary_metric, study=study, max_full_evals=1)
    assert resumed.reconstruct(original, trial_number=0).long.limit == 4
    assert StructuralOptimizer(metric=summary_metric).registry is isolated_package_registry


def test_explicit_positional_and_keyword_values_override_defaults_in_scorer_free_native_replay():
    with registry_scope() as portfolio:
        install_portfolio([], both=False)
        with constructor_defaults(init_args=(2,), init_kwargs={"marker": "outer"}):
            first = configure(dspy.Predict(WordLimit), init_args=(3,), init_kwargs={"marker": "explicit"})
            with constructor_defaults(init_args=(4,), init_kwargs={"marker": "inner"}):
                second = configure(dspy.Predict(WordLimit), init_args=(), init_kwargs={"limit": 5})
            third = configure(dspy.Predict(WordLimit))
    programs = [resolve_program(node, params={"root": "words"}, registry=portfolio) for node in (first, second, third)]
    assert [(program.limit, program.marker) for program in programs] == [(3, "explicit"), (5, "inner"), (2, "outer")]
    assert [program(text="a b c d e f").words for program in programs] == [
        ["a", "b", "c"],
        ["a", "b", "c", "d", "e"],
        ["a", "b"],
    ]


def test_nested_registry_and_constructor_scopes_capture_independent_pipelines_and_restore_outer_state(
    isolated_package_registry,
):
    events = []
    with registry_scope() as outer_registry, constructor_defaults(init_kwargs={"limit": 2}):
        register(LimitedWords, id="words", init_kwargs={"events": events})
        outer_student = configure(dspy.Predict(WordLimit))
        outer = StructuralOptimizer(metric=word_metric, max_full_evals=1)
        with registry_scope() as inner_registry, constructor_defaults(init_kwargs={"limit": 4}):
            register(ReversedWords, id="words", init_kwargs={"events": events})
            inner_student = configure(dspy.Predict(WordLimit))
            inner = StructuralOptimizer(metric=word_metric, max_full_evals=1)
        assert get_default_registry() is outer_registry
        restored_student = configure(dspy.Predict(WordLimit))
    assert get_default_registry() is isolated_package_registry
    assert outer_registry is not inner_registry
    assert events == []
    outer_program = outer.compile(
        outer_student, valset=[dspy.Example(text="a b c d e", words=["a", "b"]).with_inputs("text")]
    )
    inner_program = inner.compile(
        inner_student, valset=[dspy.Example(text="a b c d e", words=["e", "d", "c", "b"]).with_inputs("text")]
    )
    assert (outer.study.best_value, inner.study.best_value) == (100.0, 100.0)
    assert type(outer_program) is LimitedWords
    assert type(inner_program) is ReversedWords
    assert (outer_program.limit, inner_program.limit) == (2, 4)
    assert resolve_program(restored_student, params={"root": "words"}, registry=outer_registry).limit == 2


def test_scopes_do_not_construct_candidates_reconfigure_existing_modules_or_affect_plain_constructors():
    events = []
    existing = LimitedWords(7, marker="existing")
    existing_predictor = dspy.Predict(WordLimit)
    existing_predictor.demos = [dspy.Example(text="one two", words=["one"])]
    with registry_scope() as portfolio:
        with constructor_defaults(init_kwargs={"limit": 2, "marker": "ambient"}):
            install_portfolio(events, both=False)
            plain = LimitedWords(5)
            plain_predictor = dspy.Predict(WordLimit)
            configured = configure(dspy.Predict(WordLimit))
    assert events == []
    assert (existing.limit, existing.marker, existing.calls) == (7, "existing", 0)
    assert (plain.limit, plain.marker, plain.calls) == (5, "ordinary", 0)
    assert existing_predictor.demos[0].words == ["one"]
    assert plain_predictor.demos == []
    configured_program = resolve_program(configured, params={"root": "words"}, registry=portfolio)
    assert (configured_program.limit, configured_program.marker) == (2, "ambient")
    # Neither registration nor plain constructors consumed the ambient recipe.
    for untouched in (existing_predictor, plain_predictor):
        with pytest.raises(TypeError, match=r"constructor|factory"):
            resolve_program(untouched, params={"root": "words"}, registry=portfolio)
    assert events == [("LimitedWords", 2, "ambient")]


def test_exception_exit_restores_both_contexts_without_erasing_captured_native_recipes(isolated_package_registry):
    events = []
    with pytest.raises(RuntimeError, match="application failure"):
        with registry_scope() as portfolio, constructor_defaults(init_kwargs={"limit": 4}):
            install_portfolio(events, both=False)
            original = configure(dspy.Predict(WordLimit))
            optimizer = StructuralOptimizer(metric=word_metric, max_full_evals=1)
            raise RuntimeError("application failure")
    assert get_default_registry() is isolated_package_registry
    assert events == []
    replay = optimizer.reconstruct(original, params={"root": "words"})
    assert replay.limit == 4
    assert replay(text="a b c d e").words == ["a", "b", "c", "d"]
    unconfigured_after_exit = configure(dspy.Predict(WordLimit))
    with pytest.raises(TypeError, match=r"constructor|factory"):
        resolve_program(unconfigured_after_exit, params={"root": "words"}, registry=portfolio)


def test_explicit_optimizer_and_decorator_registry_override_an_ambient_registry_scope():
    explicit = ComponentRegistry()
    with registry_scope() as ambient, constructor_defaults(init_kwargs={"limit": 2}):
        register(ReversedWords, id="words")
        install_portfolio([], both=False, registry=explicit)
        original = configure(dspy.Predict(WordLimit))
        optimizer = StructuralOptimizer(registry=explicit, metric=word_metric, max_full_evals=1)
    assert len(ambient.components) == len(explicit.components) == 1
    winner = optimizer.compile(original, valset=[dspy.Example(text="a b c d", words=["a", "b"]).with_inputs("text")])
    assert type(winner) is LimitedWords
    assert optimizer.study.best_value == 100.0
    assert optimizer.registry is explicit
    assert type(resolve_program(original, params={"root": "words"}, registry=ambient)) is ReversedWords


def test_resolved_scoped_pipeline_can_be_copied_and_saved_after_both_scopes_are_gone(tmp_path):
    with registry_scope() as portfolio:
        install_portfolio([], both=False)
        with constructor_defaults(init_kwargs={"limit": 2}):
            short = configure(dspy.Predict(WordLimit))
            with constructor_defaults(init_kwargs={"limit": 4}):
                long = configure(dspy.Predict(WordLimit))
        original = Summaries(short, long)
    resolved = resolve_program(original, params={"root.a:short": "words", "root.a:long": "words"}, registry=portfolio)
    portfolio.clear()
    copied = resolved.deepcopy()
    copied.seen.append("copy only")
    assert resolved.seen == []
    target = tmp_path / "scoped-pipeline"
    resolved.save(target, save_program=True)
    loaded = dspy.load(target, allow_pickle=True)
    assert loaded(text="a b c d e").toDict() == {"short": ["a", "b"], "long": ["a", "b", "c", "d"]}
    assert (loaded.short.limit, loaded.long.limit) == (2, 4)
    assert get_default_registry().components == ()
