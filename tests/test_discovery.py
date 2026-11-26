"""Explicit nominal contract discovery on real native DSPy object graphs."""

from typing import Annotated

import dspy
import pytest

from dspy_structure.discovery import attribute_contracts, discover_contracts, get_contract
from dspy_structure.errors import LegacyAPIWarning


def legacy_call(operation, *args, **kwargs):
    """Assert the intentional deprecated route used by a compatibility test."""
    with pytest.warns(LegacyAPIWarning, match="deprecated.*next breaking release.*Use"):
        return operation(*args, **kwargs)


class Contract(dspy.Signature):
    value: str = dspy.InputField()
    answer: str = dspy.OutputField()


class SameSchema(dspy.Signature):
    value: str = dspy.InputField()
    answer: str = dspy.OutputField()


class ForwardParent(dspy.Module):
    child: "Annotated[dspy.Module, Contract]"

    def __init__(self):
        super().__init__()
        self.child = dspy.Module()


def test_native_predict_uses_exact_nominal_signature_identity():
    native = dspy.Predict(Contract)
    assert get_contract(native) is Contract
    assert discover_contracts(native)[id(native)] is Contract
    assert get_contract(dspy.Predict(SameSchema)) is SameSchema
    assert get_contract(dspy.Predict("value -> answer")) is not Contract


@pytest.mark.parametrize("signature", [None, "value -> answer", object(), 3])
def test_arbitrary_or_missing_signature_metadata_is_not_a_contract(signature):
    module = dspy.Module()
    assert get_contract(module) is None
    module.signature = signature
    assert get_contract(module) is None
    assert discover_contracts(module) == {}


def test_explicit_composite_signature_and_compiled_children_are_discovered():
    class Composite(dspy.Module):
        signature = Contract

        def __init__(self):
            super().__init__()
            self.child = dspy.Predict(SameSchema)
            self._compiled = True

    program = Composite()
    contracts = legacy_call(discover_contracts, program)
    assert contracts[id(program)] is Contract
    assert contracts[id(program.child)] is SameSchema


def test_chain_of_thought_generated_signature_does_not_restore_original_contract():
    cot = dspy.ChainOfThought(Contract)
    assert get_contract(cot) is None
    assert cot.predict.signature is not Contract
    assert "reasoning" in cot.predict.signature.fields
    assert discover_contracts(cot)[id(cot.predict)] is cot.predict.signature
    assert Contract not in discover_contracts(cot).values()


def test_inherited_forward_reference_annotation_is_resolved():
    class ChildParent(ForwardParent):
        pass

    program = ChildParent()
    assert legacy_call(attribute_contracts, program) == {"child": Contract}
    assert legacy_call(discover_contracts, program)[id(program.child)] is Contract
    assert not hasattr(program.child, "signature")


def test_module_subclass_annotation_allowed_plain_hints_and_unrelated_metadata_ignored():
    class Parent(dspy.Module):
        native: Annotated[dspy.Predict, Contract]
        plain: dspy.Predict
        label: Annotated[str, "display metadata"]
        untyped: Annotated[dspy.Module, "display metadata"]

        def __init__(self):
            super().__init__()
            self.native = dspy.Predict(Contract)
            self.plain = dspy.Module()
            self.label = "value"
            self.untyped = dspy.Module()

    parent = Parent()
    assert legacy_call(attribute_contracts, parent) == {"native": Contract}
    assert legacy_call(discover_contracts, parent) == {id(parent.native): Contract}


def test_unresolvable_forward_reference_is_an_explicit_failure():
    class Parent(dspy.Module):
        pass

    Parent.__annotations__ = {"child": "Annotated[dspy.Module, MissingNominalContract]"}

    with pytest.raises(TypeError, match="Cannot resolve class annotations"):
        attribute_contracts(Parent())


def test_unrelated_unresolved_type_checking_annotations_do_not_block_native_contracts():
    class Parent(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict(Contract)

    # Equivalent runtime annotation when MissingClient was imported only under TYPE_CHECKING.
    Parent.__annotations__ = {"client": "MissingClient"}
    parent = Parent()
    assert attribute_contracts(parent) == {}
    assert discover_contracts(parent) == {id(parent.predictor): Contract}


def test_unresolved_plain_annotation_does_not_block_inherited_typed_module():
    class Parent(ForwardParent):
        pass

    Parent.__annotations__ = {"client": "MissingClient"}
    parent = Parent()
    assert legacy_call(discover_contracts, parent) == {id(parent.child): Contract}


def test_nonstring_annotation_keys_fail_clearly():
    class Parent(dspy.Module):
        pass

    Parent.__annotations__ = {1: "MissingClient"}
    with pytest.raises(TypeError, match="annotation names must be strings"):
        attribute_contracts(Parent())


@pytest.mark.parametrize(
    "annotation",
    [
        "Annotated[dspy.Module, MissingContract]",
        "typing.Annotated[dspy.Module, MissingContract]",
        "'Annotated[dspy.Module, MissingContract]'",
    ],
)
def test_unresolved_intended_annotated_contracts_still_fail(annotation):
    class Parent(dspy.Module):
        pass

    Parent.__annotations__ = {"child": annotation}
    with pytest.raises(TypeError, match="Cannot resolve class annotations"):
        attribute_contracts(Parent())


def test_multiple_signature_metadata_rejected():
    class Parent(dspy.Module):
        child: Annotated[dspy.Module, Contract, SameSchema]

    with pytest.raises(TypeError, match="multiple DSPy signature"):
        attribute_contracts(Parent())


def test_nonmodule_annotation_base_cannot_declare_a_contract():
    class Parent(dspy.Module):
        child: Annotated[str, Contract]

    with pytest.raises(TypeError, match="must annotate a DSPy Module"):
        attribute_contracts(Parent())


@pytest.mark.parametrize("kind", ["missing", "class_owned", "nonmodule"])
def test_annotated_attributes_must_be_initialized_instance_modules(kind):
    class Parent(dspy.Module):
        child: Annotated[dspy.Module, Contract]

    if kind == "class_owned":
        Parent.child = dspy.Module()
    parent = Parent()
    if kind == "nonmodule":
        parent.child = "invalid"
    with pytest.raises(TypeError, match="Annotated module attribute"):
        legacy_call(discover_contracts, parent)


def test_annotation_conflicting_with_native_signature_rejected():
    class Parent(dspy.Module):
        child: Annotated[dspy.Module, Contract]

        def __init__(self):
            super().__init__()
            self.child = dspy.Predict(SameSchema)

    with pytest.raises(ValueError, match="Conflicting nominal contracts"):
        legacy_call(discover_contracts, Parent())


def test_later_alias_contract_prepass_and_conflicting_aliases():
    class Parent(dspy.Module):
        second: Annotated[dspy.Module, Contract]

        def __init__(self):
            super().__init__()
            self.first = dspy.Module()
            self.second = self.first

    parent = Parent()
    assert legacy_call(discover_contracts, parent) == {id(parent.first): Contract}

    class ConflictingParent(Parent):
        first: Annotated[dspy.Module, SameSchema]

    with pytest.raises(ValueError, match="Conflicting nominal contracts"):
        legacy_call(discover_contracts, ConflictingParent())


def test_discovery_does_not_mutate_modules_or_create_alternatives():
    parent = ForwardParent()
    original = dict(vars(parent.child))
    assert legacy_call(discover_contracts, parent) == {id(parent.child): Contract}
    assert vars(parent.child) == original
    with pytest.raises(TypeError, match="student must be a DSPy Module"):
        discover_contracts(object())
