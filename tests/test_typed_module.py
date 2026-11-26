"""Native generic contract identity, inheritance, rebinding and copy behavior."""

from typing import Generic, TypeVar

import dspy
import pytest

from dspy_structure.typed_module import TypedModule, typed_contract


class Contract(dspy.Signature):
    x: str = dspy.InputField()
    y: str = dspy.OutputField()


class SameSchema(dspy.Signature):
    x: str = dspy.InputField()
    y: str = dspy.OutputField()


class Concrete(TypedModule[Contract]):
    def forward(self, x):
        raise AssertionError("Contract introspection must never execute forward")


T = TypeVar("T", bound=dspy.Signature)
U = TypeVar("U", bound=dspy.Signature)
R = TypeVar("R")


class Intermediate(TypedModule[T], Generic[T]):
    pass


class Rebound(Intermediate[U], Generic[U]):
    pass


class Reordered(Intermediate[T], Generic[R, T]):
    pass


def test_thin_typed_module_retains_native_api_and_inherited_constructor():
    assert issubclass(TypedModule, dspy.Module)
    assert TypedModule.__init__ is dspy.Module.__init__
    assert TypedModule.__call__ is dspy.Module.__call__
    assert TypedModule.deepcopy is dspy.Module.deepcopy
    assert TypedModule.save is dspy.Module.save
    assert TypedModule.set_lm is dspy.Module.set_lm
    callback = dspy.utils.callback.BaseCallback()
    module = Concrete(callbacks=[callback])
    assert module.callbacks == [callback]
    assert typed_contract(module) is Contract
    assert typed_contract(Concrete) is Contract
    assert not hasattr(module, "signature")


def test_direct_parameterized_alias_can_be_inspected_without_instantiation():
    assert typed_contract(TypedModule[Contract]) is Contract
    assert typed_contract(Intermediate[Contract]) is Contract
    assert typed_contract(Rebound[SameSchema]) is SameSchema


def test_concrete_inheritance_does_not_use_inherited_stale_original_bases():
    class Child(Concrete):
        pass

    class Grandchild(Child):
        pass

    assert typed_contract(Child) is Contract
    assert typed_contract(Grandchild()) is Contract


def test_generic_intermediate_and_rebound_typevars_resolve_exact_contract():
    class Bound(Rebound[Contract]):
        pass

    class Child(Bound):
        pass

    assert typed_contract(Bound) is Contract
    assert typed_contract(Child()) is Contract


def test_multiple_reordered_generic_parameters_preserve_only_contract_binding():
    class Bound(Reordered[str, Contract]):
        pass

    assert typed_contract(Bound) is Contract
    assert typed_contract(Reordered[int, SameSchema]) is SameSchema


def test_diamond_of_same_nominal_contract_is_valid():
    class Left(Concrete):
        pass

    class Right(Intermediate[Contract]):
        pass

    class Diamond(Left, Right):
        pass

    assert typed_contract(Diamond()) is Contract


def test_diamond_of_same_schema_but_different_nominal_contracts_rejected():
    class Left(Concrete):
        pass

    class Right(Intermediate[SameSchema]):
        pass

    class Diamond(Left, Right):
        pass

    with pytest.raises(TypeError, match="conflicting nominal"):
        typed_contract(Diamond)


def test_independent_generic_branches_keep_separate_typevar_environments():
    class Left(TypedModule[T], Generic[T]):
        pass

    class Right(TypedModule[U], Generic[U]):
        pass

    class Both(Left[T], Right[U], Generic[T, U]):
        pass

    class Compatible(Both[Contract, Contract]):
        pass

    class Conflicting(Both[Contract, SameSchema]):
        pass

    assert typed_contract(Compatible) is Contract
    with pytest.raises(TypeError, match="conflicting nominal"):
        typed_contract(Conflicting)


@pytest.mark.parametrize("parameter", [int, str, type(None), list[Contract], 42, "MissingSignature"])
def test_invalid_generic_contract_parameters_fail_before_forward(parameter):
    class Invalid(TypedModule[parameter]):
        def forward(self, x):
            raise AssertionError("Invalid contracts must fail before forward")

    with pytest.raises(TypeError, match="native DSPy Signature class"):
        typed_contract(Invalid)


@pytest.mark.parametrize("subject", [TypedModule, Intermediate, Rebound, TypedModule(), Intermediate()])
def test_missing_or_unbound_generic_contract_is_not_guessed(subject):
    with pytest.raises(TypeError, match="generic parameter is unresolved"):
        typed_contract(subject)


def test_typevar_bound_is_not_a_concrete_contract_selection():
    fixed_bound = TypeVar("fixed_bound", bound=Contract)

    class Unresolved(TypedModule[fixed_bound]):
        pass

    with pytest.raises(TypeError, match="generic parameter is unresolved"):
        typed_contract(Unresolved)


def test_unresolved_diamond_branch_cannot_be_repaired_by_other_branch():
    class Diamond(Concrete, Intermediate):
        pass

    with pytest.raises(TypeError, match="generic parameter is unresolved"):
        typed_contract(Diamond)


def test_instance_original_class_metadata_is_never_used():
    direct_alias_instance = TypedModule[Contract]()
    assert direct_alias_instance.__orig_class__ == TypedModule[Contract]
    with pytest.raises(TypeError, match="generic parameter is unresolved"):
        typed_contract(direct_alias_instance)
    module = Concrete()
    module.__orig_class__ = TypedModule[SameSchema]
    assert typed_contract(module) is Contract


def test_unrelated_generics_and_native_modules_have_no_typed_contract():
    class Other(Generic[R]):
        pass

    for subject in (Other, Other[int], Other(), dspy.Module(), dspy.Predict(Contract), object, None):
        assert typed_contract(subject) is None


def test_class_introspection_does_not_construct_or_read_instance_properties():
    class NoConstruction(TypedModule[Contract]):
        def __init__(self):
            raise AssertionError("Class introspection must not construct modules")

        @property
        def signature(self):
            raise AssertionError("Typed contract lookup must not evaluate properties")

        def forward(self, x):
            raise AssertionError("Typed contract lookup must not execute forward")

    assert typed_contract(NoConstruction) is Contract


def test_native_copy_preserves_generic_contract_aliases_and_precompiled_state():
    module = Concrete()
    module.first = dspy.Predict(Contract)
    module.second = module.first
    module.first.demos = [dspy.Example(x="input", y="output")]
    module._compiled = True
    copied = module.deepcopy()
    assert typed_contract(copied) is Contract
    assert copied._compiled
    assert copied.first is copied.second
    assert copied.first is not module.first
    copied.first.demos.clear()
    assert len(module.first.demos) == 1


def test_native_generic_argument_count_validation_is_retained():
    with pytest.raises(TypeError):
        TypedModule[Contract, SameSchema]
