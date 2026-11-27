"""Explicit configure calls capture context-local constructor defaults."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, copy_context

import dspy
import pytest

from dspy_structure.configuration import _constructor_config, configure, constructor_defaults
from dspy_structure.registry import ComponentRegistry, register
from dspy_structure.typed_module import TypedModule


def configured_settings():
    return _constructor_config(configure(dspy.Module()))


def test_outside_scope_behavior_and_module_identity_remain_unchanged():
    module = dspy.Module()
    assert configure(module) is module
    assert _constructor_config(module) == (None, {})
    with constructor_defaults(init_args=[1], init_kwargs={"scope": "inside"}) as entered:
        assert entered is None
        scoped = dspy.Module()
        assert configure(scoped) is scoped
        assert _constructor_config(scoped) == ((1,), {"scope": "inside"})
    assert configured_settings() == (None, {})
    assert _constructor_config(scoped) == ((1,), {"scope": "inside"})


def test_nested_keyword_defaults_merge_and_explicit_configure_arguments_take_precedence():
    with constructor_defaults(init_args=["outer"], init_kwargs={"outer": 1, "shared": "outer"}):
        assert configured_settings() == (("outer",), {"outer": 1, "shared": "outer"})
        with constructor_defaults(init_kwargs={"inner": 2, "shared": "inner"}):
            assert configured_settings() == (("outer",), {"outer": 1, "inner": 2, "shared": "inner"})
            module = configure(dspy.Module(), init_args=["explicit"], init_kwargs={"shared": "explicit", "local": 3})
            assert _constructor_config(module) == (
                ("explicit",),
                {"outer": 1, "inner": 2, "shared": "explicit", "local": 3},
            )
        assert configured_settings() == (("outer",), {"outer": 1, "shared": "outer"})
    assert configured_settings() == (None, {})


def test_none_inherits_scoped_arguments_and_explicit_empty_sequence_resets_them():
    with constructor_defaults(init_args=["outer"], init_kwargs={"shared": 1}):
        with constructor_defaults(init_args=None, init_kwargs=None):
            inherited = configure(dspy.Module(), init_args=None, init_kwargs=None)
            assert _constructor_config(inherited) == (("outer",), {"shared": 1})
        with constructor_defaults(init_args=()):
            assert configured_settings() == ((), {"shared": 1})
            assert _constructor_config(configure(dspy.Module(), init_args=["explicit"])) == (
                ("explicit",),
                {"shared": 1},
            )
        cleared = configure(dspy.Module(), init_args=())
        assert _constructor_config(cleared) == ((), {"shared": 1})
        assert configured_settings() == (("outer",), {"shared": 1})


def test_scope_entry_shallowly_snapshots_containers_without_copying_dependencies():
    class Dependency:
        def __deepcopy__(self, memo):
            raise AssertionError("Scope setup must not copy dependencies")

    dependency = Dependency()
    args = [dependency]
    kwargs = {"resource": dependency, "value": "before"}
    manager = constructor_defaults(init_args=args, init_kwargs=kwargs)
    kwargs["value"] = "on-entry"
    with manager:
        args.clear()
        kwargs["value"] = "after-entry"
        kwargs["extra"] = True
        first = configure(dspy.Module())
        second = configure(dspy.Module())
        first_args, first_kwargs = _constructor_config(first)
        assert first_args[0] is dependency
        assert first_kwargs["resource"] is dependency
        assert first_kwargs["value"] == "on-entry"
        assert "extra" not in first_kwargs
        assert _constructor_config(second)[0][0] is dependency
        assert _constructor_config(second)[1]["resource"] is dependency
    assert _constructor_config(first)[1]["value"] == "on-entry"


def test_configured_metadata_and_nested_input_mutation_do_not_change_outer_defaults():
    outer_kwargs = {"value": "outer"}
    inner_kwargs = {"value": "inner"}
    with constructor_defaults(init_kwargs=outer_kwargs):
        with constructor_defaults(init_kwargs=inner_kwargs):
            module = configure(dspy.Module())
            inner_kwargs["value"] = "mutated input"
            _constructor_config(module)[1]["value"] = "mutated returned snapshot"
            assert configured_settings() == (None, {"value": "inner"})
        assert configured_settings() == (None, {"value": "outer"})
    assert outer_kwargs == {"value": "outer"}


def test_repeated_configure_replaces_old_metadata_using_current_scope_only():
    module = configure(dspy.Module(), init_args=["old"], init_kwargs={"old": True})
    with constructor_defaults(init_kwargs={"scope": 1}):
        assert configure(module) is module
        assert _constructor_config(module) == (None, {"scope": 1})
        configure(module, init_kwargs={"explicit": 2})
        assert _constructor_config(module) == (None, {"scope": 1, "explicit": 2})
        configure(module)
        assert _constructor_config(module) == (None, {"scope": 1})
    configure(module)
    assert _constructor_config(module) == (None, {})


def test_nested_exception_restores_parent_defaults_and_outer_exception_restores_empty_context():
    with pytest.raises(RuntimeError, match="outer failure"), constructor_defaults(init_kwargs={"outer": True}):
        with pytest.raises(ValueError, match="inner failure"), constructor_defaults(init_kwargs={"inner": True}):
            assert configured_settings() == (None, {"outer": True, "inner": True})
            raise ValueError("inner failure")
        assert configured_settings() == (None, {"outer": True})
        raise RuntimeError("outer failure")
    assert configured_settings() == (None, {})


@pytest.mark.parametrize(
    "settings",
    [
        {"init_args": "text"},
        {"init_args": b"bytes"},
        {"init_args": 3},
        {"init_kwargs": []},
        {"init_kwargs": "text"},
        {"init_kwargs": {1: "value"}},
    ],
)
def test_invalid_settings_fail_on_entry_and_never_leak_into_current_context(settings):
    with constructor_defaults(init_kwargs={"outer": True}):
        manager = constructor_defaults(**settings)
        assert configured_settings() == (None, {"outer": True})
        with pytest.raises(TypeError), manager:
            raise AssertionError("Invalid scope body must not run")
        assert configured_settings() == (None, {"outer": True})
    assert configured_settings() == (None, {})


def test_invalid_explicit_configure_does_not_mutate_scope_or_existing_module_settings():
    module = configure(dspy.Module(), init_kwargs={"existing": True})
    with constructor_defaults(init_kwargs={"scope": True}):
        with pytest.raises(TypeError):
            configure(module, init_kwargs={1: "invalid"})
        assert _constructor_config(module) == (None, {"existing": True})
        assert configured_settings() == (None, {"scope": True})


def test_scopes_do_not_intercept_constructors_registration_or_existing_markers():
    class Contract(dspy.Signature):
        x: int = dspy.InputField()
        y: int = dspy.OutputField()

    registry = ComponentRegistry()
    already_configured = configure(dspy.Module(), init_kwargs={"existing": True})
    with constructor_defaults(init_kwargs={"unknown_constructor_argument": True}):
        native = dspy.Module()
        assert _constructor_config(native) is None

        @register(registry=registry, id="native")
        class Native(TypedModule[Contract]):
            pass

        assert registry.get("native").factory is Native
        assert _constructor_config(registry.get("native").instantiate()) is None
        assert _constructor_config(already_configured) == (None, {"existing": True})
    assert _constructor_config(native) is None


def test_independent_contexts_and_copied_contexts_have_separate_defaults():
    independent = Context()
    with constructor_defaults(init_kwargs={"parent": True}):
        copied = copy_context()
        assert independent.run(configured_settings) == (None, {})
        assert copied.run(configured_settings) == (None, {"parent": True})

        def use_local_defaults():
            with constructor_defaults(init_kwargs={"local": True}):
                return configured_settings()

        assert copied.run(use_local_defaults) == (None, {"parent": True, "local": True})
        assert independent.run(use_local_defaults) == (None, {"local": True})
        assert configured_settings() == (None, {"parent": True})
    assert configured_settings() == (None, {})


def test_async_tasks_inherit_parent_defaults_but_isolate_overlapping_local_scopes():
    async def worker(name):
        with constructor_defaults(init_kwargs={"task": name}):
            before = configure(dspy.Module())
            await asyncio.sleep(0)
            after = configure(dspy.Module())
        return _constructor_config(before), _constructor_config(after), configured_settings()

    async def run():
        with constructor_defaults(init_kwargs={"parent": True}):
            results = await asyncio.gather(worker("first"), worker("second"))
            assert configured_settings() == (None, {"parent": True})
        return results

    first, second = asyncio.run(run())
    for name, result in (("first", first), ("second", second)):
        assert result[0] == result[1] == (None, {"parent": True, "task": name})
        assert result[2] == (None, {"parent": True})
    assert configured_settings() == (None, {})


def test_thread_defaults_do_not_leak_from_parent_or_previous_scope():
    def worker():
        before = configured_settings()
        with constructor_defaults(init_kwargs={"thread": True}):
            during = configured_settings()
        return before, during, configured_settings()

    with ThreadPoolExecutor(max_workers=1) as executor, constructor_defaults(init_kwargs={"parent": True}):
        before, during, after = executor.submit(worker).result(timeout=10)
        assert before == after == (None, {})
        assert during == (None, {"thread": True})
        assert executor.submit(configured_settings).result(timeout=10) == (None, {})
        assert configured_settings() == (None, {"parent": True})
