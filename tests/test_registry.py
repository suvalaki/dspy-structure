"""Registration tests exercise native signatures, factories and copied prototypes."""

import threading
from dataclasses import FrozenInstanceError

import dspy
import pytest

from dspy_structure.choice import ModuleChoice, UnresolvedModuleChoiceError
from dspy_structure.module_state import strict_copy
from dspy_structure.registry import ComponentRegistry


class Contract(dspy.Signature):
    text: str = dspy.InputField()
    answer: str = dspy.OutputField()


class SameSchema(dspy.Signature):
    text: str = dspy.InputField()
    answer: str = dspy.OutputField()


class Deterministic(dspy.Module):
    def __init__(self, answer="yes"):
        super().__init__()
        self.answer = answer

    def forward(self, **kwargs):
        return dspy.Prediction(answer=self.answer)


def test_nominal_identity_order_freeze_and_factory_laziness():
    calls = []
    metadata = {"tags": ["a"], "nested": {"value": 1}, "options": {1, 2}}
    registry = ComponentRegistry()
    spec = registry.register(Contract, lambda: calls.append(1) or Deterministic(), id="a", metadata=metadata)
    registry.register(SameSchema, Deterministic, id="same")
    snapshot = registry.snapshot()
    registry.register(Contract, Deterministic, id="b")
    assert calls == []
    assert [item.id for item in registry.find(Contract)] == ["a", "b"]
    assert [item.id for item in snapshot.find(Contract)] == ["a"]
    assert snapshot.find(SameSchema)[0].id == "same"
    assert registry.get("a") is snapshot.get("a") is spec
    assert spec.instantiate() is not spec.instantiate()
    assert calls == [1, 1]
    metadata["tags"].append("b")
    metadata["nested"]["value"] = 3
    assert spec.metadata["tags"] == ("a",)
    assert spec.metadata["nested"]["value"] == 1
    assert spec.metadata["options"] == frozenset({1, 2})
    with pytest.raises(TypeError):
        spec.metadata["nested"]["value"] = 5
    with pytest.raises(FrozenInstanceError):
        spec.id = "other"
    with pytest.raises(KeyError, match="Unknown"):
        snapshot.get("missing")
    with pytest.raises(KeyError):
        registry.get("missing")


@pytest.mark.parametrize("signature", ["text -> answer", object, Contract(text="x", answer="y")])
def test_invalid_nominal_contract(signature):
    with pytest.raises(TypeError, match="Signature class"):
        ComponentRegistry().register(signature, Deterministic, id="x")
    with pytest.raises(TypeError, match="Signature class"):
        ModuleChoice(signature)


@pytest.mark.parametrize("component_id", ["", None, 5])
def test_invalid_ids(component_id):
    with pytest.raises(ValueError, match="nonempty"):
        ComponentRegistry().register(Contract, Deterministic, id=component_id)


def test_duplicate_and_invalid_factory_and_factory_result():
    registry = ComponentRegistry()
    registry.register(Contract, Deterministic, id="x")
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(Contract, Deterministic, id="x")
    with pytest.raises(TypeError, match="callable"):
        registry.register(Contract, None, id="bad")
    with pytest.raises(TypeError, match="zero arguments"):
        registry.register(Contract, lambda required: Deterministic(), id="bad")
    bad = registry.register(Contract, lambda: "bad", id="bad")
    with pytest.raises(TypeError, match="DSPy Module"):
        bad.instantiate()
    with pytest.raises(TypeError, match="prototype"):
        registry.register_module(Contract, object(), id="prototype")


def test_precompiled_prototype_preserves_state_and_isolation():
    prototype = dspy.ChainOfThought(Contract)
    prototype.predict.demos = [dspy.Example(text="a", answer="b")]
    prototype._compiled = True
    registry = ComponentRegistry()
    registered = registry.register_module(Contract, prototype, id="compiled")
    prototype.predict.demos.clear()
    first, second = registered.instantiate(), registered.instantiate()
    assert first._compiled and second._compiled
    assert first.predict.demos[0].answer == "b"
    first.predict.demos.clear()
    assert len(second.predict.demos) == 1


def test_native_copy_fallback_rejected_and_ordinary_aliases_preserved():
    module = Deterministic()
    module.one = module.two = Deterministic()
    module.data = [module.one]
    copied = strict_copy(module)
    assert copied.one is copied.two is copied.data[0]
    assert copied.one is not module.one
    module.lock = threading.Lock()
    with pytest.raises(TypeError, match=r"shared reference|mutable module state"):
        strict_copy(module)
    with pytest.raises(TypeError, match=r"shared reference|mutable module state"):
        ComponentRegistry().register_module(Contract, module, id="unsafe")


def test_copy_fallback_with_only_one_mutable_resource_rejected():
    module = Deterministic()
    module.lock = threading.Lock()
    with pytest.raises(TypeError, match="retained mutable"):
        strict_copy(module)


def test_custom_copy_merging_independent_module_state_rejected():
    class MergingCopy(Deterministic):
        def __init__(self):
            super().__init__()
            self.left = [1]
            self.right = [1]

        def deepcopy(self):
            result = MergingCopy()
            result.left = result.right
            return result

    with pytest.raises(TypeError, match="merged distinct"):
        strict_copy(MergingCopy())


def test_slot_state_isolation_and_noninspectable_factory():
    class SlotState:
        __slots__ = "data"

        def __init__(self):
            self.data = [1]

    module = Deterministic()
    module.state = SlotState()
    module.options = frozenset({1, 2})
    copied = strict_copy(module)
    copied.state.data.append(2)
    assert module.state.data == [1]

    class Factory:
        @property
        def __signature__(self):
            raise ValueError("signature unavailable")

        def __call__(self):
            return Deterministic()

    assert isinstance(ComponentRegistry().register(Contract, Factory(), id="factory").instantiate(), dspy.Module)


def test_copy_isolates_bound_method_receivers_and_keeps_functions():
    module = Deterministic()
    module.callback = module.forward
    module.function = lambda value: value
    copied = strict_copy(module)
    assert copied.callback.__self__ is copied
    assert copied.function("value") == "value"

    class RetainedMethodCopy(Deterministic):
        def __init__(self):
            super().__init__()
            self.callback = self.forward

        def deepcopy(self):
            result = RetainedMethodCopy()
            result.callback = self.callback
            return result

    with pytest.raises(TypeError, match="shared reference"):
        strict_copy(RetainedMethodCopy())


def test_copy_validates_mixed_dictionary_and_inherited_private_slots():
    class BaseState:
        __slots__ = ("__values", "uninitialized")

        def __init__(self):
            self.__values = []

        @property
        def values(self):
            return self.__values

    class MixedState(BaseState):
        __slots__ = ("__dict__", "__weakref__")

        def __init__(self):
            super().__init__()
            self.regular = [1]

    module = Deterministic()
    module.state = MixedState()
    copied = strict_copy(module)
    copied.state.values.append(2)
    copied.state.regular.append(3)
    assert module.state.values == []
    assert module.state.regular == [1]

    class UnsafeMixedState(MixedState):
        def __deepcopy__(self, memo):
            result = UnsafeMixedState()
            result._BaseState__values = self.values
            return result

    module.state = UnsafeMixedState()
    with pytest.raises(TypeError, match="retained mutable"):
        strict_copy(module)


def test_native_copy_override_must_return_a_module():
    class InvalidCopy(Deterministic):
        def deepcopy(self):
            return {}

    with pytest.raises(TypeError, match="deepcopy must return a DSPy Module"):
        strict_copy(InvalidCopy())


def test_container_subclass_state_isolation_is_also_validated():
    class MutableBag(dict):
        def __init__(self):
            super().__init__()
            self.values_list = []

        def __deepcopy__(self, memo):
            result = MutableBag()
            result.values_list = self.values_list
            return result

    module = Deterministic()
    module.data = MutableBag()
    with pytest.raises(TypeError, match="retained mutable"):
        strict_copy(module)


@pytest.mark.parametrize("container", [set, frozenset])
def test_native_module_unordered_immutable_state_is_preserved(container):
    module = Deterministic()
    module.options = container({None, True, 3, 1.5, 2j, "label", b"bytes", ("nested", frozenset({2, 4}))})
    copied = strict_copy(module)
    assert type(copied.options) is container
    assert copied.options == module.options
    assert copied is not module


@pytest.mark.parametrize("container", [set, frozenset])
def test_unordered_noncopyable_mutable_members_are_explicitly_rejected(container):
    class SharedState:
        def __init__(self):
            self.values = []

        def __deepcopy__(self, memo):
            return self

    state = SharedState()
    module = Deterministic()
    module.options = container({state})
    with pytest.raises(TypeError, match="unsupported mutable unordered module state"):
        strict_copy(module)
    assert state.values == []


@pytest.mark.parametrize("container", [set, frozenset])
def test_unordered_tuple_subclass_mutable_attributes_are_not_immutable_atoms(container):
    class StatefulTuple(tuple):
        def __new__(cls):
            value = super().__new__(cls, (1,))
            value.mutable = []
            return value

        def __getnewargs__(self):
            return ()

    module = Deterministic()
    module.options = container({StatefulTuple()})
    with pytest.raises(TypeError, match="unsupported mutable unordered module state"):
        strict_copy(module)


@pytest.mark.parametrize("candidates", [[], ["a", "a"], "a", [None], [""]])
def test_bad_choice_candidates(candidates):
    with pytest.raises(ValueError, match="unique IDs"):
        ModuleChoice(Contract, candidates=candidates)


@pytest.mark.parametrize("key", ["", 3])
def test_bad_shared_key(key):
    with pytest.raises(ValueError, match="shared_key"):
        ModuleChoice(Contract, shared_key=key)


def test_unresolved_native_choice_has_no_predictors():
    choice = ModuleChoice(Contract, candidates=["a"], shared_key="key")
    assert choice.candidates == ("a",)
    assert choice.named_predictors() == []
    with pytest.raises(UnresolvedModuleChoiceError, match="Compile"):
        choice(text="test")
