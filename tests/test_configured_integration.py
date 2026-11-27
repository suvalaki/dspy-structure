"""Configured decorators compose constructor-dependent, offline native programs."""

import dspy
import optuna
import pytest

import dspy_structure.registry as registry_module
from dspy_structure import (
    ComponentRegistry,
    StructuralOptimizer,
    TypedModule,
    get_default_registry,
    register,
    resolve_program,
)
from tests.test_typed_integration import (
    ExtractionSignature,
    NormalizationSignature,
    OriginalNormalizer,
    OriginalTokenizer,
    ReportSignature,
    TokenizationSignature,
)


class ConfiguredNormalizer(TypedModule[NormalizationSignature]):
    def __init__(self, replacements, *, lowercase, events=None, component_id="student-normalizer"):
        super().__init__()
        self.replacements = replacements
        self.lowercase = lowercase
        self.seen = []
        if events is not None:
            events.append(component_id)

    def forward(self, token):
        self.seen.append(token)
        normalized = token.lower() if self.lowercase else token
        return dspy.Prediction(normalized=self.replacements.get(normalized, normalized))


class ConfiguredTokenizer(TypedModule[TokenizationSignature]):
    def __init__(self, separator, *, reverse, events=None, component_id="student-tokenizer"):
        super().__init__()
        self.separator = separator
        self.reverse = reverse
        self.normalizer = OriginalNormalizer()
        if events is not None:
            events.append(component_id)

    def forward(self, document):
        tokens = [self.normalizer(token=part).normalized for part in document.split(self.separator)]
        return dspy.Prediction(tokens=tokens[::-1] if self.reverse else tokens)


class ConfiguredHierarchical(TypedModule[ExtractionSignature]):
    def __init__(self, prefix, *, unique, events=None, component_id="student-extractor"):
        super().__init__()
        self.prefix = prefix
        self.unique = unique
        self.tokenizer = OriginalTokenizer()
        if events is not None:
            events.append(component_id)

    def forward(self, document):
        tokens = self.tokenizer(document=document).tokens
        tokens = list(dict.fromkeys(tokens)) if self.unique else tokens
        return dspy.Prediction(facts=[self.prefix + token for token in tokens])


class ConfiguredFlat(TypedModule[ExtractionSignature]):
    def __init__(self, lookup, *, prefix, events=None, component_id="flat"):
        super().__init__()
        self.lookup = lookup
        self.prefix = prefix
        if events is not None:
            events.append(component_id)

    def forward(self, document):
        return dspy.Prediction(facts=[self.prefix + token for token in self.lookup.get(document, [])])


class ConfiguredReport(TypedModule[ReportSignature]):
    def __init__(self, label):
        super().__init__()
        self.label = label
        self.history = []
        self.extractor = ConfiguredHierarchical("student:", unique=False)

    def forward(self, document):
        self.history.append(document)
        return dspy.Prediction(report="|".join(self.extractor(document=document).facts))


@pytest.fixture(autouse=True)
def isolated_default_registry(monkeypatch):
    registry = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", registry)
    return registry


def install_configured_portfolio(events, *, registry=None):
    entries = [
        ("hierarchical", ConfiguredHierarchical, ("fact:",), {"unique": True}),
        (
            "flat",
            ConfiguredFlat,
            ({"A A B": ["a", "b"], "C C D": ["c", "d"]},),
            {"prefix": "fact:"},
        ),
        ("tokens-space", ConfiguredTokenizer, (" ",), {"reverse": False}),
        ("tokens-fields", ConfiguredTokenizer, (";",), {"reverse": True}),
        ("lower", ConfiguredNormalizer, ({},), {"lowercase": True}),
        ("alias", ConfiguredNormalizer, ({"A": "alpha"},), {"lowercase": False}),
    ]
    for component_id, module_class, args, kwargs in entries:
        decorated = register(
            id=component_id,
            registry=registry,
            init_args=args,
            init_kwargs={**kwargs, "events": events, "component_id": component_id},
        )(module_class)
        assert decorated is module_class


def parameters(*, flat=False, tokenizer="tokens-space", normalizer="lower"):
    extraction_path = "root.a:extractor"
    if flat:
        return {extraction_path: "flat"}
    tokenizer_path = extraction_path + "::hierarchical.a:tokenizer"
    normalizer_path = tokenizer_path + "::" + tokenizer + ".a:normalizer"
    return {
        extraction_path: "hierarchical",
        tokenizer_path: tokenizer,
        normalizer_path: normalizer,
    }


def examples():
    return [
        dspy.Example(document="A A B", report="fact:a|fact:b").with_inputs("document"),
        dspy.Example(document="C C D", report="fact:c|fact:d").with_inputs("document"),
    ]


def metric(example, prediction):
    return float(example.report == prediction.report)


@pytest.mark.parametrize("flat", [False, True])
def test_configured_conditional_portfolio_constructs_only_selected_active_branch(flat):
    events = []
    install_configured_portfolio(events)
    assert events == []
    assert len(get_default_registry().components) == 6
    original = ConfiguredReport("configured student")
    program = resolve_program(original, params=parameters(flat=flat))

    assert events == (["flat"] if flat else ["hierarchical", "tokens-space", "lower"])
    assert program(document="A A B").report == "fact:a|fact:b"
    assert program.label == "configured student"
    assert program.history == ["A A B"]
    assert original.history == []
    assert original.extractor.prefix == "student:"
    assert original.extractor.unique is False
    assert program.extractor.prefix == "fact:"
    assert hasattr(program.extractor, "tokenizer") is not flat
    if not flat:
        assert program.extractor.tokenizer.separator == " "
        assert program.extractor.tokenizer.reverse is False
        assert program.extractor.tokenizer.normalizer.lowercase is True
        assert program.extractor.tokenizer.normalizer.seen == ["A", "A", "B"]


def test_independent_configurations_of_same_classes_have_distinct_conditional_paths_and_behavior():
    events = []
    install_configured_portfolio(events)
    program = resolve_program(
        ConfiguredReport("fields"), params=parameters(tokenizer="tokens-fields", normalizer="alias")
    )
    assert program(document="A;B;A").report == "fact:alpha|fact:B"
    assert events == ["hierarchical", "tokens-fields", "alias"]
    assert program.extractor.tokenizer.separator == ";"
    assert program.extractor.tokenizer.reverse is True
    assert program.extractor.tokenizer.normalizer.replacements == {"A": "alpha"}


@pytest.mark.parametrize("sampler_class", [optuna.samplers.RandomSampler, optuna.samplers.TPESampler])
def test_native_optimizer_evaluates_both_configured_shapes_and_replays_winner(sampler_class):
    events = []
    install_configured_portfolio(events)
    study = optuna.create_study(direction="maximize", sampler=sampler_class(seed=7))
    study.enqueue_trial(parameters())
    study.enqueue_trial(parameters(flat=True))
    optimizer = StructuralOptimizer(metric=metric, study=study, max_full_evals=2, num_threads=1)
    original = ConfiguredReport("report-v1")
    winner = optimizer.compile(original, valset=examples())

    assert [trial.params for trial in study.trials] == [parameters(), parameters(flat=True)]
    assert [trial.value for trial in study.trials] == [100.0, 100.0]
    assert [trial.user_attrs["metric_calls"] for trial in study.trials] == [2, 2]
    assert optimizer.budget.used == 4
    assert events == ["hierarchical", "tokens-space", "lower", "flat"]
    assert winner(document="C C D").report == "fact:c|fact:d"
    replay = optimizer.reconstruct(original, trial_number=study.best_trial.number)
    assert replay(document="A A B").report == "fact:a|fact:b"
    assert original.history == []
    assert original.extractor.prefix == "student:"
    assert winner.label == replay.label == original.label


def test_explicit_configured_registry_is_isolated_from_default_with_same_ids():
    isolated = ComponentRegistry()
    events = []
    install_configured_portfolio(events, registry=isolated)
    register(
        ConfiguredFlat,
        id="flat",
        init_args=({"A A B": ["global"]},),
        init_kwargs={"prefix": "default:"},
    )
    original = ConfiguredReport("separate portfolios")
    explicit = resolve_program(original, params=parameters(flat=True), registry=isolated)
    default = resolve_program(original, params=parameters(flat=True))

    assert explicit(document="A A B").report == "fact:a|fact:b"
    assert default(document="A A B").report == "default:global"
    assert len(isolated.components) == 6
    assert len(get_default_registry().components) == 1
    assert events == ["flat"]


def test_configured_registration_snapshots_outer_containers_and_retains_dependency_references():
    replacements = {"a": "alpha"}
    args = [replacements]
    kwargs = {"lowercase": True}
    decorator = register(id="configured", init_args=args, init_kwargs=kwargs)
    args[0] = {"a": "wrong argument"}
    kwargs["lowercase"] = False
    decorator(ConfiguredNormalizer)
    replacements["b"] = "beta"

    program = resolve_program(OriginalNormalizer(), params={"root": "configured"})
    assert program.replacements is replacements
    assert program(token="A").normalized == "alpha"
    assert program(token="B").normalized == "beta"
    assert program.lowercase is True


def test_frozen_optimizer_keeps_configured_factories_after_registry_clear():
    events = []
    install_configured_portfolio(events)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=5))
    study.enqueue_trial(parameters())
    optimizer = StructuralOptimizer(metric=metric, study=study, max_full_evals=1, num_threads=1)
    original = ConfiguredReport("frozen")
    winner = optimizer.compile(original, valset=examples())
    get_default_registry().clear()
    register(
        ConfiguredFlat,
        id="flat",
        init_args=({"A A B": ["new registry"]},),
        init_kwargs={"prefix": "changed:"},
    )

    replay = optimizer.reconstruct(original, params=parameters())
    assert winner(document="A A B").report == replay(document="A A B").report == "fact:a|fact:b"
    assert events == ["hierarchical", "tokens-space", "lower"] * 2
    assert resolve_program(original, params=parameters(flat=True))(document="A A B").report == "changed:new registry"


def test_resolved_configured_program_copies_and_saves_native_state_without_registry(tmp_path):
    events = []
    install_configured_portfolio(events)
    program = resolve_program(ConfiguredReport("saved configuration"), params=parameters())
    copied = program.deepcopy()
    copied.history.append("copy only")
    copied.extractor.tokenizer.normalizer.seen.append("copy token")
    assert program.history == []
    assert program.extractor.tokenizer.normalizer.seen == []
    get_default_registry().clear()
    target = tmp_path / "configured-program"
    program.save(target, save_program=True)
    loaded = dspy.load(target, allow_pickle=True)

    assert loaded.label == "saved configuration"
    assert loaded.extractor.prefix == "fact:"
    assert loaded.extractor.tokenizer.separator == " "
    assert loaded.extractor.tokenizer.normalizer.lowercase is True
    assert loaded(document="A A B").report == "fact:a|fact:b"
    assert get_default_registry().components == ()
    assert events == ["hierarchical", "tokens-space", "lower"]
