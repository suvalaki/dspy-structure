"""Resolve class and adapter selections before constructing native programs."""

import json

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

from dspy_structure import Build, Registry, TypedModule


class Task(dspy.Signature):
    """Transform an integer."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class SameSchema(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Step(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Constant(TypedModule[Task]):
    def __init__(self, offset=0, resource=None):
        super().__init__()
        self.offset, self.resource = offset, resource

    def forward(self, x):
        return dspy.Prediction(y=x + self.offset)


class Increment(TypedModule[Step]):
    def __init__(self, amount=1):
        super().__init__()
        self.amount = amount

    def forward(self, x):
        return dspy.Prediction(y=x + self.amount)


class Pipeline(TypedModule[Task]):
    def __init__(self, first, second):
        super().__init__()
        self.first, self.second = first, second

    def forward(self, x):
        return self.second(x=self.first(x=x).y)


class AffineStep(TypedModule[Step]):
    def __init__(self, multiplier=1, *, bias=2):
        super().__init__()
        self.multiplier, self.bias = multiplier, bias

    def forward(self, x):
        return dspy.Prediction(y=x * self.multiplier + self.bias)


class NestedStep(TypedModule[Step]):
    def __init__(self, child):
        super().__init__()
        self.child = child

    def forward(self, x):
        return self.child(x=x)


def populated_registry():
    registry = Registry()
    registry.register(Task, Constant, id="direct", description="Apply the supplied offset once.")
    registry.register(
        Task, Pipeline, id="pipeline", children={"first": Step, "second": Step}, description="Compose two steps."
    )
    registry.register(Step, Increment, id="increment")
    registry.adapter("direct")(lambda build, **kwargs: Constant(**kwargs))
    registry.adapter("increment")(lambda build, *, amount: Increment(amount))

    @registry.adapter("pipeline")
    def parent(build, *, offset):
        return Pipeline(build.child("first", amount=offset), build.child("second", amount=2 * offset))

    return registry


def pattern_registry():
    registry = Registry()
    registry.register(Task, Pipeline, id="parent", children={"first": Step, "second": Step})
    registry.register(Step, Increment, id="inc")
    registry.register(Step, AffineStep, id="affine")
    registry.adapter("inc")(lambda build: Increment())
    registry.adapter("affine")(lambda build: AffineStep())
    return registry


def parent_params(first="inc", second="affine"):
    return {"root": "parent", "root::parent.a:first": first, "root::parent.a:second": second}


def install_parent(registry, pattern=None, events=None, label="selected"):
    @registry.adapter("parent", children=pattern)
    def parent(build):
        if events is not None:
            events.append(label)
        return Pipeline(build.child("first"), build.child("second"))

    return parent


def test_class_registration_is_lazy_nominal_and_defaults_to_qualified_identity():
    class Counted(TypedModule[Task]):
        def __init__(self):
            raise AssertionError("Enrollment must not construct classes")

    registry = Registry()
    registry.register(Task, Counted)
    record = registry.components[0]
    assert record.id == f"{Counted.__module__}.{Counted.__qualname__}"
    assert record.implementation is Counted
    assert registry.candidates(Task) == (record,)
    assert registry.candidates(SameSchema) == ()
    with pytest.raises((AttributeError, TypeError)):
        record.id = "changed"
    with pytest.raises(TypeError):
        record.children["new"] = Step


@pytest.mark.parametrize("signature", [None, "x -> y", int, Task(x=1, y=2)])
def test_registration_requires_a_nominal_signature_class(signature):
    with pytest.raises(TypeError):
        Registry().register(signature, Constant)


@pytest.mark.parametrize(
    "implementation", [None, object(), Constant(), lambda build: Constant(), dspy.Module, Increment]
)
def test_factories_instances_untyped_and_wrong_contract_classes_reject(implementation):
    with pytest.raises(TypeError):
        Registry().register(Task, implementation)


def test_unresolved_generic_class_rejects_at_registration():
    class Unresolved(TypedModule):
        pass

    with pytest.raises(TypeError, match="unresolved"):
        Registry().register(Task, Unresolved)


@pytest.mark.parametrize("identifier", ["", 2, False])
def test_registration_requires_nonempty_string_override(identifier):
    with pytest.raises((TypeError, ValueError)):
        Registry().register(Task, Constant, id=identifier)


def test_duplicate_ids_default_collisions_and_invalid_descriptions_reject():
    registry = Registry()
    with pytest.raises(TypeError):
        registry.register(Task, Constant, description=42)
    registry.register(Task, Constant, id="same")
    with pytest.raises(ValueError):
        registry.register(Step, Increment, id="same")

    def define():
        class Duplicate(TypedModule[Task]):
            pass

        return Duplicate

    first, second = define(), define()
    registry.register(Task, first)
    with pytest.raises(ValueError):
        registry.register(Task, second)


@pytest.mark.parametrize("children", [[], "first", {"": Step}, {3: Step}, {"first": "x -> y"}, {"first": Constant}])
def test_children_require_named_nominal_contracts(children):
    with pytest.raises((TypeError, ValueError)):
        Registry().register(Task, Pipeline, children=children)


def test_multiple_ids_are_allowed_but_type_references_are_resolved_once_and_must_be_unique():
    registry = Registry()
    registry.register(Task, Constant, id="a")
    registry.adapter(Constant)(lambda build: Constant())
    registry.register(Task, Constant, id="b")
    with pytest.raises(ValueError, match=r"[Aa]mbig"):
        registry.adapter(Constant)
    registry.adapter("b")(lambda build: Constant(2))
    assert registry.build(Task, optuna.trial.FixedTrial({"root": "a"})).offset == 0
    assert registry.build(Task, optuna.trial.FixedTrial({"root": "b"})).offset == 2


def test_unknown_references_never_enroll_classes_automatically():
    registry = Registry()
    with pytest.raises(ValueError):
        registry.adapter(Constant)
    registry.register(Task, Pipeline, id="parent", children={"first": Step})
    with pytest.raises(ValueError):
        registry.adapter("parent", children={"first": Increment})
    assert len(registry.components) == 1


def test_declared_children_and_adapter_type_references_are_snapshotted_at_enrollment():
    registry = Registry()
    declarations = {"first": Step, "second": Step}
    registry.register(Task, Pipeline, id="parent", children=declarations)
    declarations["first"] = SameSchema
    assert registry.components[0].children["first"] is Step
    registry.register(Step, Increment, id="inc")
    registry.register(Step, AffineStep, id="affine")
    registry.adapter("inc")(lambda build: Increment())
    registry.adapter("affine")(lambda build: AffineStep())
    events = []
    install_parent(registry, events=events, label="fallback")
    install_parent(registry, {"first": Increment}, events, "specific")
    registry.register(Step, Increment, id="second-inc")
    registry.adapter("second-inc")(lambda build: Increment(4))
    with pytest.raises(ValueError, match="ambig"):
        registry.adapter("parent", children={"first": Increment})
    registry.build(Task, optuna.trial.FixedTrial(parent_params("second-inc", "affine")))
    assert events == ["fallback"]


@pytest.mark.parametrize("reference", [None, 3, object(), lambda: Constant(), "missing"])
def test_invalid_or_unknown_parent_adapter_references_reject(reference):
    with pytest.raises((TypeError, ValueError)):
        Registry().adapter(reference)


def test_adapter_function_must_be_callable():
    registry = Registry()
    registry.register(Task, Constant, id="leaf")
    with pytest.raises(TypeError):
        registry.adapter("leaf")(object())


@pytest.mark.parametrize(
    "pattern", [[], {"missing": Step}, {"first": SameSchema}, {"first": Task}, {"first": "missing"}, {"first": 4}]
)
def test_patterns_require_declared_children_and_matching_nominal_references(pattern):
    with pytest.raises((TypeError, ValueError)):
        pattern_registry().adapter("parent", children=pattern)


def test_wrong_nominal_component_reference_rejects_even_with_same_schema():
    registry = pattern_registry()
    registry.register(Task, Constant, id="wrong-contract")
    with pytest.raises((TypeError, ValueError)):
        registry.adapter("parent", children={"first": "wrong-contract"})


def test_duplicate_normalized_signature_and_component_patterns_reject():
    registry = pattern_registry()
    install_parent(registry)
    with pytest.raises(ValueError, match=r"[Dd]uplicate"):
        install_parent(registry, {"first": Step, "second": Step})
    install_parent(registry, {"first": Increment})
    with pytest.raises(ValueError, match=r"[Dd]uplicate"):
        install_parent(registry, {"first": "inc"})


@pytest.mark.parametrize("reverse", [False, True])
def test_componentwise_specificity_beats_partial_and_contract_fallback_independent_of_order(reverse):
    registry = pattern_registry()
    events = []
    patterns = [
        (None, "fallback"),
        ({"first": Increment}, "partial"),
        ({"first": "inc", "second": AffineStep}, "exact"),
    ]
    for pattern, label in reversed(patterns) if reverse else patterns:
        install_parent(registry, pattern, events, label)
    program = registry.build(Task, optuna.trial.FixedTrial(parent_params()))
    assert events == ["exact"]
    assert program(x=2).y == 5
    events.clear()
    registry.build(Task, optuna.trial.FixedTrial(parent_params("inc", "inc")))
    assert events == ["partial"]
    events.clear()
    registry.build(Task, optuna.trial.FixedTrial(parent_params("affine", "inc")))
    assert events == ["fallback"]


def test_incomparable_patterns_are_ambiguous_before_any_adapter_runs():
    registry = pattern_registry()
    events = []
    install_parent(registry, {"first": "inc"}, events, "left")
    install_parent(registry, {"second": "affine"}, events, "right")
    with pytest.raises(ValueError, match=r"[Aa]mbig"):
        registry.build(Task, optuna.trial.FixedTrial(parent_params()))
    assert events == []


def test_pattern_constraint_count_is_not_a_tiebreaker():
    registry = Registry()
    registry.register(Task, Pipeline, id="parent", children={"first": Step, "second": Step, "third": Step})
    registry.register(Step, Increment, id="inc")
    registry.adapter("inc")(lambda build: Increment())
    registry.adapter("parent", children={"first": "inc", "second": "inc"})(lambda build: Pipeline(None, None))
    registry.adapter("parent", children={"third": "inc"})(lambda build: Pipeline(None, None))
    with pytest.raises(ValueError, match=r"[Aa]mbig"):
        registry.build(Task, optuna.trial.FixedTrial({**parent_params("inc", "inc"), "root::parent.a:third": "inc"}))


def test_no_matching_parent_adapter_fails_before_leaf_constructors():
    calls = []

    class Counted(Increment):
        def __init__(self):
            super().__init__()
            calls.append("constructed")

    registry = Registry()
    registry.register(Task, Pipeline, id="parent", children={"first": Step, "second": Step})
    registry.register(Step, Counted, id="counted")
    registry.register(Step, Increment, id="other")
    registry.adapter("counted")(lambda build: Counted())
    registry.adapter("other")(lambda build: Increment())
    install_parent(registry, {"first": "other"})
    with pytest.raises(ValueError, match="parent"):
        registry.build(Task, optuna.trial.FixedTrial(parent_params("counted", "counted")))
    assert calls == []


def test_missing_deep_adapter_prevents_all_parent_and_sibling_construction():
    registry = Registry()
    calls = []
    registry.register(Task, Pipeline, id="parent", children={"first": Step, "second": Step})
    registry.register(Step, Increment, id="inc")
    registry.register(Step, NestedStep, id="nested", children={"grand": Step})

    @registry.adapter("parent")
    def parent(build):
        calls.append("parent")
        return Pipeline(build.child("first"), build.child("second"))

    @registry.adapter("inc")
    def leaf(build):
        calls.append("leaf")
        return Increment()

    params = {**parent_params("inc", "nested"), "root::parent.a:second::nested.a:grand": "inc"}
    with pytest.raises(ValueError, match="nested"):
        registry.build(Task, optuna.trial.FixedTrial(params))
    assert calls == []


def test_all_direct_siblings_are_selected_before_grandchildren_and_before_adapters():
    registry = Registry()
    calls = []
    registry.register(Task, Pipeline, id="parent", children={"first": Step, "second": Step})
    registry.register(Step, NestedStep, id="nested", children={"grand": Step})
    registry.register(Step, Increment, id="inc")
    study = optuna.create_study(direction="maximize")
    params = {**parent_params("nested", "inc"), "root::parent.a:first::nested.a:grand": "inc"}
    study.enqueue_trial(params)
    trial = study.ask()

    @registry.adapter("parent")
    def parent(build):
        calls.append(("parent", list(trial.params)))
        return Pipeline(build.child("first"), build.child("second"))

    @registry.adapter("nested")
    def nested(build):
        calls.append(("nested", list(trial.params)))
        return NestedStep(build.child("grand"))

    @registry.adapter("inc")
    def leaf(build):
        calls.append(("inc", list(trial.params)))
        return Increment()

    assert registry.build(Task, trial)(x=2).y == 4
    assert [name for name, _ in calls] == ["parent", "nested", "inc", "inc"]
    assert all(selected == list(params) for _, selected in calls)


def test_failed_first_build_freezes_component_and_adapter_enrollment_and_pending_decorators():
    registry = Registry()
    registry.register(Task, Constant, id="leaf")
    pending = registry.adapter("leaf")
    with pytest.raises(ValueError, match="leaf"):
        registry.build(Task, optuna.trial.FixedTrial({"root": "leaf"}))
    with pytest.raises(RuntimeError):
        registry.register(Task, Constant, id="late")
    with pytest.raises(RuntimeError):
        registry.adapter("leaf")
    with pytest.raises(RuntimeError):
        pending(lambda build: Constant())


def test_missing_and_invalid_native_fixed_choices_fail():
    registry = populated_registry()
    for params in ({}, {"root": "unknown"}, {"root": "pipeline"}):
        with pytest.raises(ValueError):
            registry.build(Task, optuna.trial.FixedTrial(params), offset=1)
    with pytest.raises(ValueError):
        Registry().build(Task, optuna.trial.FixedTrial({}))


def test_native_fixed_trial_ignores_inactive_supplied_params():
    trial = optuna.trial.FixedTrial({"root": "direct", "old.inactive": "ignored"})
    assert populated_registry().build(Task, trial, offset=5).offset == 5
    assert trial.params == {"root": "direct"}


def test_explicit_values_metadata_and_native_replay():
    registry = populated_registry()
    study = optuna.create_study(direction="maximize")
    study.enqueue_trial({"root": "pipeline"})
    trial = study.ask()
    program = registry.build(Task, trial, offset=3)
    assert type(program) is Pipeline
    assert program.first is not program.second
    assert (program.first.amount, program.second.amount) == (3, 6)
    assert program(x=2).y == 11
    assert len(trial.params) == 3
    assert set(trial.user_attrs["construction"]) == set(trial.params)
    metadata = json.dumps(trial.user_attrs["construction"])
    assert "Compose two steps" in metadata
    assert '"offset":' not in metadata and '"amount":' not in metadata
    assert registry.build(Task, optuna.trial.FixedTrial(trial.params), offset=3)(x=2).y == 11


def test_parent_patterns_map_settings_into_heterogeneous_child_constructor_arguments():
    registry = Registry()
    registry.register(Task, Pipeline, id="parent", children={"first": Step, "second": Step})
    registry.register(Step, Increment, id="inc")
    registry.register(Step, AffineStep, id="affine")
    registry.adapter("inc")(lambda build, *, amount: Increment(amount))
    registry.adapter("affine")(lambda build, *, multiplier, bias: AffineStep(multiplier, bias=bias))

    @registry.adapter("parent", children={"first": Increment, "second": AffineStep})
    def before(build, *, left_offset, right_offset):
        return Pipeline(
            build.child("first", amount=left_offset), build.child("second", multiplier=1, bias=right_offset)
        )

    @registry.adapter("parent", children={"first": AffineStep, "second": Increment})
    def after(build, *, left_offset, right_offset):
        return Pipeline(
            build.child("first", multiplier=2, bias=left_offset), build.child("second", amount=right_offset)
        )

    first = registry.build(Task, optuna.trial.FixedTrial(parent_params()), left_offset=2, right_offset=7)
    second = registry.build(
        Task, optuna.trial.FixedTrial(parent_params("affine", "inc")), left_offset=11, right_offset=-3
    )
    assert (first.first.amount, first.second.bias) == (2, 7)
    assert (second.first.bias, second.second.amount) == (11, -3)
    assert first(x=5).y == 14 and second(x=5).y == 18


def test_inactive_classes_and_adapters_stay_unused_fresh_builds_preserve_resource_references():
    class Inactive(Constant):
        def __init__(self):
            raise AssertionError("Inactive constructors must not run")

    registry = Registry()
    saved = []
    registry.register(Task, Constant, id="selected")
    registry.register(Task, Inactive, id="inactive")

    @registry.adapter("selected")
    def selected(build, **kwargs):
        saved.append(build)
        return Constant(**kwargs)

    @registry.adapter("inactive")
    def inactive(build):
        raise AssertionError("Inactive adapters must not run")

    resource = object()
    first = registry.build(Task, optuna.trial.FixedTrial({"root": "selected"}), resource=resource)
    second = registry.build(Task, optuna.trial.FixedTrial({"root": "selected"}), resource=resource)
    assert first is not second
    assert first.resource is second.resource is resource
    for build in saved:
        assert isinstance(build, Build)
        with pytest.raises(RuntimeError):
            build.child("deferred")


def test_alias_reuse_materializes_one_child_once():
    registry = Registry()
    registry.register(Task, Pipeline, id="alias", children={"shared": Step})
    registry.register(Step, Increment, id="inc")
    calls = []

    @registry.adapter("inc")
    def leaf(build):
        calls.append("leaf")
        return Increment(3)

    @registry.adapter("alias")
    def parent(build):
        child = build.child("shared")
        return Pipeline(child, child)

    trial = optuna.trial.FixedTrial({"root": "alias", "root::alias.a:shared": "inc"})
    program = registry.build(Task, trial)
    assert program.first is program.second and calls == ["leaf"]
    assert len(trial.params) == 2 and program(x=2).y == 8


@pytest.mark.parametrize("name", ["missing", "", None, 4])
def test_unknown_child_requests_reject(name):
    registry = Registry()
    registry.register(Task, Constant, id="parent")

    @registry.adapter("parent")
    def parent(build):
        build.child(name)
        return Constant()

    with pytest.raises((TypeError, ValueError)):
        registry.build(Task, optuna.trial.FixedTrial({"root": "parent"}))


def test_failed_child_cannot_be_retried_or_counted_as_consumed():
    registry = Registry()
    registry.register(Task, Pipeline, id="parent", children={"first": Step})
    registry.register(Step, Increment, id="inc")
    calls = []

    @registry.adapter("inc")
    def leaf(build):
        calls.append("attempt")
        raise RuntimeError("construction failed")

    @registry.adapter("parent")
    def parent(build):
        with pytest.raises(RuntimeError, match="construction failed"):
            build.child("first")
        with pytest.raises(ValueError):
            build.child("first")
        return Pipeline(Increment(), Increment())

    with pytest.raises(ValueError, match=r"consum|child"):
        registry.build(Task, optuna.trial.FixedTrial({"root": "parent", "root::parent.a:first": "inc"}))
    assert calls == ["attempt"]


def test_repeated_successful_requests_and_unconsumed_children_reject():
    for repeated in (True, False):
        registry = pattern_registry()

        @registry.adapter("parent")
        def parent(build, *, repeated=repeated):
            first = build.child("first")
            if repeated:
                build.child("first")
            return Pipeline(first, Increment())

        with pytest.raises(ValueError):
            registry.build(Task, optuna.trial.FixedTrial(parent_params()))


def test_application_exceptions_propagate_without_retry_and_close_contexts():
    registry = Registry()
    saved = []
    marker = RuntimeError("application constructor failure")
    registry.register(Task, Constant, id="parent")

    @registry.adapter("parent")
    def parent(build):
        saved.append(build)
        raise marker

    with pytest.raises(RuntimeError) as caught:
        registry.build(Task, optuna.trial.FixedTrial({"root": "parent"}))
    assert caught.value is marker and len(saved) == 1
    with pytest.raises(RuntimeError):
        saved[0].child("late")


def test_selected_adapter_argument_binding_never_retries_a_fallback():
    registry = pattern_registry()
    calls = []
    install_parent(registry, events=calls, label="fallback")

    @registry.adapter("parent", children={"first": "inc", "second": "affine"})
    def specific(build, *, required):
        calls.append("specific")
        return Pipeline(build.child("first"), build.child("second"))

    with pytest.raises(TypeError, match="required"):
        registry.build(Task, optuna.trial.FixedTrial(parent_params()))
    assert calls == []


def test_actual_constructor_failure_propagates_unchanged():
    marker = RuntimeError("native class initialization failed")

    class Failing(Constant):
        def __init__(self):
            raise marker

    registry = Registry()
    registry.register(Task, Failing, id="failing")
    registry.adapter("failing")(lambda build: Failing())
    with pytest.raises(RuntimeError) as caught:
        registry.build(Task, optuna.trial.FixedTrial({"root": "failing"}))
    assert caught.value is marker


@pytest.mark.parametrize("result", [None, object(), dspy.Module(), Increment(), dspy.Predict(Task)])
def test_adapter_must_return_the_exact_selected_class(result):
    registry = Registry()
    registry.register(Task, Constant, id="selected")
    registry.adapter("selected")(lambda build: result)
    with pytest.raises(TypeError):
        registry.build(Task, optuna.trial.FixedTrial({"root": "selected"}))


def test_selected_class_cannot_be_substituted_by_a_subclass():
    class Subclass(Constant):
        pass

    registry = Registry()
    registry.register(Task, Constant, id="selected")
    registry.adapter("selected")(lambda build: Subclass())
    with pytest.raises(TypeError):
        registry.build(Task, optuna.trial.FixedTrial({"root": "selected"}))


def test_native_predict_requires_exact_runtime_nominal_contract():
    registry = Registry()
    registry.register(Task, dspy.Predict, id="native")
    registry.adapter("native")(lambda build: dspy.Predict(SameSchema))
    with pytest.raises(TypeError):
        registry.build(Task, optuna.trial.FixedTrial({"root": "native"}))


def test_consistent_predict_hybrid_executes_and_conflicting_hybrid_rejects_enrollment():
    class Consistent(dspy.Predict, TypedModule[Task]):
        pass

    class Conflicting(dspy.Predict, TypedModule[SameSchema]):
        pass

    registry = Registry()
    with pytest.raises(TypeError):
        registry.register(Task, Conflicting)
    registry.register(Task, Consistent, id="hybrid")
    registry.adapter("hybrid")(lambda build: Consistent(Task))
    program = registry.build(Task, optuna.trial.FixedTrial({"root": "hybrid"}))
    with dspy.context(lm=DummyLM([{"y": 8}])):
        assert program(x=7).y == 8


def test_adapter_cannot_change_a_registered_predict_hybrid_runtime_signature():
    class Hybrid(dspy.Predict, TypedModule[Task]):
        pass

    registry = Registry()
    registry.register(Task, Hybrid, id="hybrid")
    registry.adapter("hybrid")(lambda build: Hybrid(SameSchema))
    with pytest.raises(TypeError, match="conflicting"):
        registry.build(Task, optuna.trial.FixedTrial({"root": "hybrid"}))


def test_branch_names_escape_delimiters_without_collisions():
    registry = Registry()
    registry.register(Task, Pipeline, id="parent.id:/%", children={"a.b:c/%": Step, "a%2Eb:c/%": Step})
    registry.register(Step, Increment, id="leaf")
    registry.adapter("leaf")(lambda build: Increment())

    @registry.adapter("parent.id:/%")
    def parent(build):
        return Pipeline(build.child("a.b:c/%"), build.child("a%2Eb:c/%"))

    trial = optuna.create_study(direction="maximize").ask()
    registry.build(Task, trial)
    children = sorted(set(trial.params) - {"root"})
    assert len(children) == 2
    assert all("parent%2Eid%3A%2F%25" in name and "a.b" not in name for name in children)


@pytest.mark.parametrize("setting", ["max_depth", "max_choices"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2", None])
def test_limits_are_positive_integer_configuration(setting, value):
    with pytest.raises((TypeError, ValueError)):
        Registry(**{setting: value})


@pytest.mark.parametrize("setting", ["max_depth", "max_choices"])
def test_recursive_selection_is_bounded_before_adapters(setting):
    registry = Registry(**{setting: 2})
    registry.register(Task, Constant, id="recursive", children={"again": Task})
    calls = []

    @registry.adapter("recursive")
    def recurse(build):
        calls.append("must not construct")
        return Constant()

    with pytest.raises(ValueError):
        registry.build(Task, optuna.create_study(direction="maximize").ask())
    assert calls == []


@pytest.mark.parametrize("trial", [None, {}, object()])
def test_build_requires_native_trial(trial):
    with pytest.raises(TypeError):
        populated_registry().build(Task, trial, offset=1)
