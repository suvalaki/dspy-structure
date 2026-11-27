"""Context-local registry selection preserves explicit portfolios and lifetimes."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, copy_context
from threading import Barrier

import dspy
import pytest

import dspy_structure.registry as registry_module
from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule, register
from dspy_structure.registry import get_default_registry, registry_scope


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Increment(TypedModule[Contract]):
    def forward(self, x):
        return dspy.Prediction(y=x + 1)


@pytest.fixture(autouse=True)
def isolated_process_registry(monkeypatch):
    registry = ComponentRegistry()
    monkeypatch.setattr(registry_module, "_default_registry", registry)
    return registry


def ids(registry):
    return [component.id for component in registry.snapshot().components]


def test_fresh_scope_routes_registration_without_changing_the_package_registry(isolated_process_registry):
    register(id="global")(Increment)
    with registry_scope() as scoped:
        assert scoped is get_default_registry()
        assert scoped is not isolated_process_registry
        assert ids(scoped) == []
        assert register(id="local")(Increment) is Increment
        snapshot = scoped.snapshot()
    assert get_default_registry() is isolated_process_registry
    assert ids(isolated_process_registry) == ["global"]
    assert ids(scoped) == ["local"]
    register(id="later", registry=scoped)(Increment)
    assert ids(scoped) == ["local", "later"]
    assert [component.id for component in snapshot.components] == ["local"]
    with registry_scope() as fresh:
        assert fresh is not scoped
        assert ids(fresh) == []


def test_nested_scopes_restore_previous_targets_and_retain_registrations(isolated_process_registry):
    selected = ComponentRegistry()
    with registry_scope(selected) as outer:
        assert outer is selected
        register(id="outer")(Increment)
        with registry_scope() as inner:
            register(id="inner")(Increment)
            assert get_default_registry() is inner
        assert get_default_registry() is outer
        assert ids(outer) == ["outer"]
        with registry_scope(outer) as same:
            assert same is outer
            register(id="same")(Increment)
        assert get_default_registry() is outer
    assert get_default_registry() is isolated_process_registry
    assert ids(selected) == ["outer", "same"]
    assert ids(inner) == ["inner"]
    assert ids(isolated_process_registry) == []


def test_exception_restores_scope_without_rolling_back_registrations(isolated_process_registry):
    with registry_scope() as outer:
        with pytest.raises(RuntimeError, match="application failure"):
            with registry_scope() as inner:
                register(id="retained")(Increment)
                raise RuntimeError("application failure")
        assert get_default_registry() is outer
        assert ids(inner) == ["retained"]
    assert get_default_registry() is isolated_process_registry


def test_explicit_registry_argument_wins_over_the_active_scope(isolated_process_registry):
    explicit = ComponentRegistry()
    with registry_scope() as scoped:
        register(id="explicit", registry=explicit)(Increment)
        assert ids(scoped) == []
        assert get_default_registry() is scoped
    assert ids(explicit) == ["explicit"]
    assert ids(isolated_process_registry) == []


def test_decorator_selects_default_at_application_time(isolated_process_registry):
    created_outside = register(id="applied-inside")
    explicit = ComponentRegistry()
    with registry_scope() as scoped:
        created_outside(Increment)
        created_inside = register(id="applied-outside")
        explicit_inside = register(id="explicit-outside", registry=explicit)
    created_inside(Increment)
    explicit_inside(Increment)
    assert ids(scoped) == ["applied-inside"]
    assert ids(isolated_process_registry) == ["applied-outside"]
    assert ids(explicit) == ["explicit-outside"]


@pytest.mark.parametrize("invalid", [object(), {}, False])
def test_invalid_scope_argument_does_not_change_the_active_registry(invalid):
    with registry_scope() as outer:
        with pytest.raises(TypeError, match="ComponentRegistry"):
            with registry_scope(invalid):
                raise AssertionError("Invalid scope must not enter")
        assert get_default_registry() is outer


def test_independent_contexts_do_not_replace_the_calling_context_default(isolated_process_registry):
    with registry_scope() as parent:
        assert Context().run(get_default_registry) is isolated_process_registry
        inherited = copy_context()
        assert inherited.run(get_default_registry) is parent

        def isolated_registration():
            with registry_scope() as scoped:
                register(id="context")(Increment)
                return scoped

        child = inherited.run(isolated_registration)
        assert inherited.run(get_default_registry) is parent
        assert get_default_registry() is parent
        assert ids(parent) == []
        assert ids(child) == ["context"]


def test_async_tasks_inherit_then_independently_scope_their_registries():
    async def worker(name):
        with registry_scope() as scoped:
            register(id=name)(Increment)
            await asyncio.sleep(0)
            assert get_default_registry() is scoped
            return scoped

    async def inherited_default():
        await asyncio.sleep(0)
        return get_default_registry()

    async def exercise(parent):
        first, second, inherited = await asyncio.gather(worker("first"), worker("second"), inherited_default())
        assert first is not second
        assert ids(first) == ["first"]
        assert ids(second) == ["second"]
        assert inherited is parent
        assert get_default_registry() is parent

    with registry_scope() as parent:
        asyncio.run(exercise(parent))
        assert ids(parent) == []


def test_threads_use_independent_scope_targets(isolated_process_registry):
    barrier = Barrier(2)

    def worker(name):
        before = get_default_registry()
        with registry_scope() as scoped:
            register(id=name)(Increment)
            barrier.wait(timeout=5)
            assert get_default_registry() is scoped
        return before, scoped, get_default_registry()

    with registry_scope() as parent, ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(worker, "first")
        second = executor.submit(worker, "second")
        first_before, first_registry, first_after = first.result(timeout=10)
        second_before, second_registry, second_after = second.result(timeout=10)
        assert get_default_registry() is parent
        assert ids(parent) == []
    assert first_before is first_after is isolated_process_registry
    assert second_before is second_after is isolated_process_registry
    assert first_registry is not second_registry
    assert ids(first_registry) == ["first"]
    assert ids(second_registry) == ["second"]


def test_optimizer_captures_scope_registry_and_can_compile_and_replay_after_exit(isolated_process_registry):
    with registry_scope() as scoped:
        register(id="increment")(Increment)
        optimizer = StructuralOptimizer(
            metric=lambda example, prediction: float(example.y == prediction.y), max_full_evals=1, num_threads=1
        )
        assert optimizer.registry is scoped
    assert get_default_registry() is isolated_process_registry
    assert ids(isolated_process_registry) == []
    source = dspy.Predict(Contract)
    winner = optimizer.compile(source, valset=[dspy.Example(x=2, y=3).with_inputs("x")])
    assert winner(x=3).y == 4
    assert optimizer.study.best_value == 100.0
    assert optimizer.study.best_params == {"root": "increment"}
    assert optimizer.reconstruct(source, params={"root": "increment"})(x=4).y == 5
    assert ids(scoped) == ["increment"]
