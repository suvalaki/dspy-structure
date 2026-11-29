"""Named providers are lazy, per-build, ordinary application dependencies."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier

import dspy
import optuna
import pytest

from dspy_structure import Build, DecisionSampler, Registry, TypedModule
from tests.test_registry_build import Constant, Increment, Pipeline, Step, Task
from tests.test_upstream_decision import install_provider_response, provider_lm


@dataclass
class Resource:
    amount: int = 7
    label: str = "private-resource-value"


class SpecializedResource(Resource):
    pass


@dataclass
class WrappedResource:
    child: Resource


class ResourceProgram(TypedModule[Task]):
    def __init__(self, first, second):
        super().__init__()
        self.first, self.second = first, second

    def forward(self, x):
        return dspy.Prediction(y=x + self.first.amount + self.second.amount)


class ResourceStep(TypedModule[Step]):
    def __init__(self, resource):
        super().__init__()
        self.resource = resource

    def forward(self, x):
        return dspy.Prediction(y=x + self.resource.amount)


def fixed():
    return optuna.trial.FixedTrial({"root": "program"})


def base_registry():
    registry = Registry()
    registry.register(Task, Constant, id="program")
    return registry


def resource_program_registry(provider):
    registry = Registry()
    registry.register(Task, ResourceProgram, id="program")
    registry.dependency(Resource, id="resource")
    registry.adapter("resource")(provider)

    @registry.adapter("program")
    def program(build):
        return ResourceProgram(build.shared(Resource), build.shared("resource"))

    return registry


def test_provider_is_lazy_repeated_requests_share_one_value_and_inference_does_not_rebuild():
    calls = []

    def provider(build):
        calls.append("provided")
        return Resource()

    registry = resource_program_registry(provider)
    registry.dependency(WrappedResource, id="unused")

    @registry.adapter("unused")
    def unused(build):
        raise AssertionError("Unused dependencies must not be provided")

    assert calls == []
    trial = fixed()
    program = registry.build(Task, trial)
    assert program.first is program.second
    assert calls == ["provided"]
    assert program(x=2).y == 16
    assert program(x=3).y == 17
    assert calls == ["provided"]
    assert trial.params == {"root": "program"}


def test_dependencies_use_default_qualified_ids_and_builtin_python_types():
    registry = base_registry()
    registry.dependency(Resource)
    registry.dependency(dict)
    registry.adapter(Resource)(lambda build: Resource())
    registry.adapter(dict)(lambda build: {"resource": build.shared(Resource)})

    @registry.adapter("program")
    def program(build):
        qualified = f"{Resource.__module__}.{Resource.__qualname__}"
        resource = build.shared(qualified)
        assert build.shared(dict)["resource"] is resource
        return Constant(resource=resource)

    assert registry.build(Task, fixed()).resource.amount == 7


@pytest.mark.parametrize("provided_type", [None, Resource(), lambda: Resource(), 3, "resource"])
def test_dependency_declarations_require_classes_not_values_or_factories(provided_type):
    with pytest.raises(TypeError):
        Registry().dependency(provided_type)


@pytest.mark.parametrize("identifier", ["", False, 3])
def test_dependency_ids_require_nonempty_strings(identifier):
    with pytest.raises((TypeError, ValueError)):
        Registry().dependency(Resource, id=identifier)


@pytest.mark.parametrize("dependency_first", [True, False])
def test_component_and_dependency_ids_share_one_collision_checked_namespace(dependency_first):
    registry = Registry()
    if dependency_first:
        registry.dependency(Resource, id="collision")
        with pytest.raises(ValueError):
            registry.register(Task, Constant, id="collision")
    else:
        registry.register(Task, Constant, id="collision")
        with pytest.raises(ValueError):
            registry.dependency(Resource, id="collision")


def test_default_dependency_id_collision_never_overwrites_a_provider():
    registry = Registry()
    registry.dependency(Resource)
    with pytest.raises(ValueError):
        registry.dependency(Resource)


def test_explicit_dependency_ids_distinguish_values_but_type_shorthand_requires_uniqueness():
    registry = base_registry()
    registry.dependency(Resource, id="one")
    registry.dependency(Resource, id="two")
    registry.adapter("one")(lambda build: Resource(1))
    registry.adapter("two")(lambda build: Resource(2))
    with pytest.raises(ValueError, match="ambig"):
        registry.adapter(Resource)

    @registry.adapter("program")
    def program(build):
        with pytest.raises(ValueError, match="ambig"):
            build.shared(Resource)
        first, second = build.shared("one"), build.shared("two")
        assert first is build.shared("one") and second is build.shared("two")
        assert first is not second
        return Constant(resource=(first, second))

    assert [value.amount for value in registry.build(Task, fixed()).resource] == [1, 2]


def test_adapter_type_shorthand_considers_both_kinds_but_shared_type_only_dependencies():
    registry = base_registry()
    registry.dependency(Constant, id="constant-resource")
    with pytest.raises(ValueError, match="ambig"):
        registry.adapter(Constant)
    registry.adapter("constant-resource")(lambda build: Constant(5))

    @registry.adapter("program")
    def program(build):
        return Constant(resource=build.shared(Constant))

    assert registry.build(Task, fixed()).resource.offset == 5


@pytest.mark.parametrize("reference", ["unknown", Resource, None, 3])
def test_unknown_shared_references_do_not_enroll_anything(reference):
    registry = base_registry()

    @registry.adapter("program")
    def program(build):
        build.shared(reference)
        return Constant()

    with pytest.raises((TypeError, ValueError)):
        registry.build(Task, fixed())


def test_shared_rejects_a_component_id_and_unregistered_component_type():
    registry = base_registry()

    @registry.adapter("program")
    def program(build):
        for reference in ("program", Constant):
            with pytest.raises((TypeError, ValueError)):
                build.shared(reference)
        return Constant()

    assert type(registry.build(Task, fixed())) is Constant


def test_provider_patterns_are_empty_and_cannot_be_used_as_structural_children():
    registry = base_registry()
    registry.dependency(Resource, id="resource")
    with pytest.raises((TypeError, ValueError)):
        registry.adapter("resource", children={"child": Task})
    registry.adapter("resource", children={})(lambda build: Resource())
    with pytest.raises(ValueError):
        registry.adapter("resource")(lambda build: Resource())
    registry.register(Task, Pipeline, id="parent", children={"first": Step})
    with pytest.raises((TypeError, ValueError)):
        registry.adapter("parent", children={"first": "resource"})
    registry.adapter("program")(lambda build: Constant(resource=build.shared(Resource)))
    assert registry.build(Task, fixed()).resource.amount == 7


def test_first_build_freezes_dependency_and_provider_adapter_enrollment():
    registry = base_registry()
    registry.dependency(Resource, id="resource")
    pending = registry.adapter("resource")
    registry.adapter("program")(lambda build: Constant())
    registry.build(Task, fixed())
    with pytest.raises(RuntimeError):
        registry.dependency(WrappedResource)
    with pytest.raises(RuntimeError):
        registry.adapter("resource")
    with pytest.raises(RuntimeError):
        pending(lambda build: Resource())


def test_parent_and_nested_children_share_without_hoisting_or_additional_native_parameters():
    registry = Registry()
    registry.register(Task, Pipeline, id="program", children={"left": Step, "right": Step})
    registry.register(Step, ResourceStep, id="step")
    registry.dependency(Resource, id="resource")
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    calls = []

    @registry.adapter("resource")
    def resource(build):
        calls.append(list(trial.params))
        return Resource()

    @registry.adapter("step")
    def leaf(build):
        return ResourceStep(build.shared(Resource))

    @registry.adapter("program")
    def parent(build):
        resource = build.shared(Resource)
        program = Pipeline(build.child("left"), build.child("right"))
        program.resource = resource
        return program

    program = registry.build(Task, trial)
    assert program.resource is program.first.resource is program.second.resource
    assert calls == [["root", "root::program.a:left", "root::program.a:right"]]
    assert len(trial.params) == 3
    encoded = json.dumps(trial.user_attrs, allow_nan=False)
    assert "private-resource-value" not in encoded
    assert set(trial.user_attrs["construction"]) == set(trial.params)
    assert program(x=2).y == 16


def test_structural_dispatch_failure_does_not_request_even_a_lazy_dependency():
    registry = base_registry()
    registry.dependency(Resource, id="resource")
    calls = []
    registry.adapter("resource")(lambda build: (calls.append("provided"), Resource())[1])
    with pytest.raises(ValueError, match="adapter"):
        registry.build(Task, fixed())
    assert calls == []


def test_provider_can_request_other_dependencies_and_all_contexts_expire():
    registry = base_registry()
    registry.dependency(Resource, id="base")
    registry.dependency(WrappedResource, id="wrapper")
    saved = []

    @registry.adapter("base")
    def base(build):
        saved.append(build)
        return Resource()

    @registry.adapter("wrapper")
    def wrapper(build):
        saved.append(build)
        return WrappedResource(build.shared(Resource))

    @registry.adapter("program")
    def program(build):
        saved.append(build)
        wrapper = build.shared(WrappedResource)
        assert wrapper.child is build.shared(Resource)
        return Constant(resource=wrapper)

    assert registry.build(Task, fixed()).resource.child.amount == 7
    assert len(saved) == 3
    for build in saved:
        assert isinstance(build, Build)
        with pytest.raises(RuntimeError):
            build.shared(Resource)


def test_provider_cannot_borrow_the_requesters_structural_children():
    registry = Registry()
    registry.register(Task, Pipeline, id="program", children={"left": Step, "right": Step})
    registry.register(Step, Increment, id="inc")
    registry.dependency(Resource, id="resource")
    child_calls = []

    @registry.adapter("inc")
    def increment(build):
        child_calls.append("constructed")
        return Increment()

    @registry.adapter("resource")
    def resource(build):
        build.child("left")
        return Resource()

    @registry.adapter("program")
    def parent(build):
        build.shared(Resource)
        return Pipeline(build.child("left"), build.child("right"))

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        registry.build(Task, optuna.create_study(direction="maximize").ask())
    assert child_calls == []


def test_provider_does_not_receive_root_arguments_and_shared_accepts_no_argument_overlays():
    registry = base_registry()
    registry.dependency(Resource, id="resource")

    @registry.adapter("resource")
    def resource(build, *, value):
        return Resource(value)

    @registry.adapter("program")
    def parent(build, *, value):
        with pytest.raises(TypeError):
            build.shared(Resource, value=value)
        return Constant(resource=build.shared(Resource))

    with pytest.raises(TypeError, match="value"):
        registry.build(Task, fixed(), value=4)


def test_provider_subclass_values_are_allowed():
    registry = resource_program_registry(lambda build: SpecializedResource(4))
    program = registry.build(Task, fixed())
    assert type(program.first) is SpecializedResource
    assert program.first is program.second


@pytest.mark.parametrize("provided_type,value", [(type(None), None), (bool, False), (int, 0), (dict, {})])
def test_falsy_dependency_values_are_successes_and_are_cached(provided_type, value):
    registry = base_registry()
    registry.dependency(provided_type, id="value")
    calls = []

    @registry.adapter("value")
    def provider(build):
        calls.append("provided")
        return value

    @registry.adapter("program")
    def program(build):
        first = build.shared("value")
        second = build.shared("value")
        assert first is second
        return Constant(resource=first)

    assert registry.build(Task, fixed()).resource is value
    assert calls == ["provided"]


@pytest.mark.parametrize("failure_kind", ["raised", "wrong_type", "missing_adapter", "binding"])
def test_failed_values_are_memoized_with_same_exception_no_retry_and_fresh_next_build(failure_kind):
    registry = base_registry()
    registry.dependency(Resource, id="resource")
    calls, failures, contexts = [], [], []
    marker = RuntimeError("provider failed")
    if failure_kind == "binding":

        @registry.adapter("resource")
        def resource(build, *, required):
            calls.append("must not be invoked")
            return Resource(required)

    elif failure_kind != "missing_adapter":

        @registry.adapter("resource")
        def resource(build):
            calls.append("attempt")
            contexts.append(build)
            if failure_kind == "raised":
                raise marker
            return object()

    @registry.adapter("program")
    def program(build):
        current = []
        for _ in range(2):
            try:
                build.shared(Resource)
            except (TypeError, ValueError, RuntimeError) as error:
                current.append(error)
        assert len(current) == 2 and current[0] is current[1]
        if failure_kind == "raised":
            assert current[0] is marker
        failures.append(current[0])
        return Constant()

    registry.build(Task, fixed())
    registry.build(Task, fixed())
    assert len(failures) == 2
    assert calls == ([] if failure_kind in ("missing_adapter", "binding") else ["attempt", "attempt"])
    for build in contexts:
        with pytest.raises(RuntimeError):
            build.shared(Resource)


def test_dependency_cycles_report_the_path_and_memoize_the_failure_without_retry():
    registry = base_registry()
    registry.dependency(Resource, id="base")
    registry.dependency(WrappedResource, id="wrapper")
    calls = []

    @registry.adapter("base")
    def base(build):
        calls.append("base")
        build.shared("wrapper")
        return Resource()

    @registry.adapter("wrapper")
    def wrapper(build):
        calls.append("wrapper")
        return WrappedResource(build.shared("base"))

    @registry.adapter("program")
    def parent(build):
        failures = []
        for _ in range(2):
            try:
                build.shared("base")
            except (ValueError, RuntimeError) as error:
                failures.append(error)
        assert len(failures) == 2 and failures[0] is failures[1]
        assert "base" in str(failures[0]) and "wrapper" in str(failures[0])
        return Constant()

    registry.build(Task, fixed())
    assert calls == ["base", "wrapper"]


def test_a_provider_cannot_hide_a_dependency_cycle_by_catching_it_and_returning_a_value():
    registry = base_registry()
    registry.dependency(Resource, id="resource")
    calls, inner_failures = [], []

    @registry.adapter("resource")
    def provider(build):
        calls.append("attempt")
        try:
            build.shared("resource")
        except (ValueError, RuntimeError) as error:
            inner_failures.append(error)
        return Resource()

    @registry.adapter("program")
    def program(build):
        for _ in range(2):
            with pytest.raises((ValueError, RuntimeError)) as caught:
                build.shared("resource")
            assert caught.value is inner_failures[0]
        return Constant()

    registry.build(Task, fixed())
    assert calls == ["attempt"]


def test_caught_provider_failure_does_not_poison_another_dependency():
    registry = base_registry()
    registry.dependency(Resource, id="bad")
    registry.dependency(Resource, id="good")
    registry.adapter("bad")(lambda build: object())
    registry.adapter("good")(lambda build: Resource(9))

    @registry.adapter("program")
    def parent(build):
        with pytest.raises(TypeError):
            build.shared("bad")
        return Constant(resource=build.shared("good"))

    assert registry.build(Task, fixed()).resource.amount == 9


def test_fresh_builds_and_native_replay_have_independent_caches_and_native_serialization_preserves_aliases(tmp_path):
    calls = []

    def resource(build):
        value = Resource()
        calls.append(value)
        return value

    registry = resource_program_registry(resource)
    initial = registry.build(Task, fixed())
    replay = registry.build(Task, fixed())
    assert initial.first is initial.second
    assert replay.first is replay.second
    assert initial.first is not replay.first
    assert len(calls) == 2
    destination = tmp_path / "resource-program"
    initial.save(destination, save_program=True)
    loaded = dspy.load(destination, allow_pickle=True)
    assert loaded.first is loaded.second
    assert loaded(x=2).y == 16
    assert len(calls) == 2
    assert not any(isinstance(value, (Registry, Build, optuna.Study)) for value in vars(loaded).values())


def test_nested_builds_on_one_registry_use_independent_caches():
    registry = base_registry()
    registry.dependency(Resource, id="resource")
    nesting = False
    nested_programs, calls = [], []

    @registry.adapter("resource")
    def resource(build):
        nonlocal nesting
        calls.append("inner" if nesting else "outer")
        if not nesting:
            nesting = True
            try:
                nested_programs.append(registry.build(Task, fixed()))
            finally:
                nesting = False
        return Resource()

    @registry.adapter("program")
    def parent(build):
        value = build.shared(Resource)
        assert value is build.shared(Resource)
        return Constant(resource=value)

    outer = registry.build(Task, fixed())
    assert outer.resource is not nested_programs[0].resource
    assert calls == ["outer", "inner"]


def test_concurrent_builds_on_one_registry_have_no_shared_values_or_in_progress_state():
    barrier = Barrier(2)

    def resource(build):
        barrier.wait(timeout=5)
        return Resource()

    registry = resource_program_registry(resource)
    with ThreadPoolExecutor(max_workers=2) as executor:
        programs = list(executor.map(lambda _: registry.build(Task, fixed()), range(2)))
    assert all(program.first is program.second for program in programs)
    assert programs[0].first is not programs[1].first


def test_named_dependencies_do_not_enter_decision_model_evidence_or_add_selector_calls(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.0, "b": 1.0})
    registry = Registry()
    registry.register(Task, Constant, id="a")
    registry.register(Task, Constant, id="b")
    registry.dependency(Resource, id="private-dependency")
    calls = []
    registry.adapter("private-dependency")(lambda build: (calls.append("provided"), Resource())[1])
    registry.adapter("a")(lambda build: Constant(resource=build.shared(Resource)))
    registry.adapter("b")(lambda build: Constant(resource=build.shared(Resource)))
    lm = provider_lm("generative")
    try:
        sampler = DecisionSampler(lm=lm, seed=3)
        trial = optuna.create_study(direction="maximize", sampler=sampler).ask()
        program = registry.build(Task, trial)
        assert program.resource.amount == 7
        assert calls == ["provided"] and len(requests) == 1
        assert trial.params == {"root": "b"}
        assert list(sampler.decisions[trial.number]) == ["root"]
        encoded = json.dumps(requests[0][1]) + json.dumps(trial.user_attrs)
        assert "private-dependency" not in encoded and "private-resource-value" not in encoded
    finally:
        lm.close()


def test_executable_lifecycle_lesson_keeps_cleanup_application_owned():
    from examples.dependencies import run_example

    result = run_example()
    assert result["local_provider_calls"] == 0
    assert result["sharing_provider_calls"] == {"primary_db": 3, "config": 3, "reporting_db": 1}
    assert result["separate_build_caches"] is True
    assert result["failed_provider_attempts"] == 1
    assert result["caller_closed_every_pool"] is True
    assert result["metric_calls"] == 4
    assert result["best_params"]["root"] == "pair"
    assert not {"primary_db", "reporting_db", "config"}.intersection(result["best_params"])
