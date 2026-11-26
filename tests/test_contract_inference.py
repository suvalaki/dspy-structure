"""Declared return contracts and strict nonexecuting graph contract inference."""

from typing import Annotated

import dspy
import pytest

from dspy_structure import ContractError
from dspy_structure.discovery import discover_contracts, forward_contract, get_contract
from dspy_structure.errors import LegacyAPIWarning


def legacy_call(operation, *args, **kwargs):
    """Assert the intentional deprecated route used by a compatibility test."""
    with pytest.warns(LegacyAPIWarning, match="deprecated.*next breaking release.*Use"):
        return operation(*args, **kwargs)


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class OtherContract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Declared(dspy.Module):
    def forward(self, x) -> Annotated[dspy.Prediction, Contract]:
        raise AssertionError("Declared forward must not run during discovery")


class NativeDelegate(dspy.Module):
    signature = Contract

    def forward(self, x):
        raise AssertionError("Native typed delegate must not run during discovery")


class Forwarder(dspy.Module):
    def __init__(self):
        super().__init__()
        self.child = NativeDelegate()

    def forward(self, x):
        return self.child(x=x)


def test_declared_forward_return_supplies_exact_contract_without_execution():
    program = Declared()
    assert legacy_call(forward_contract, program, "root") is Contract
    assert legacy_call(discover_contracts, program, infer=True) == {id(program): Contract}
    assert discover_contracts(program, infer=False) == {}


def test_prediction_subclass_is_a_valid_explicit_return_contract_base():
    class Result(dspy.Prediction):
        pass

    class Program(dspy.Module):
        def forward(self, x):
            raise AssertionError("Explicit return metadata must bypass source inference")

    Program.forward.__annotations__["return"] = Annotated[Result, Contract]
    program = Program()
    assert legacy_call(discover_contracts, program, infer=True)[id(program)] is Contract


@pytest.mark.parametrize("native_type", ["composite", "predictor"])
def test_native_contract_and_forward_return_must_not_conflict(native_type):
    if native_type == "composite":

        class Program(dspy.Module):
            signature = Contract

            def forward(self, x) -> Annotated[dspy.Prediction, OtherContract]:
                raise AssertionError("Conflicting declaration must not execute")

        program = Program()
    else:

        class Predictor(dspy.Predict):
            def forward(self, **kwargs) -> Annotated[dspy.Prediction, OtherContract]:
                raise AssertionError("Conflicting native predictor metadata must not execute")

        program = Predictor(Contract)
    with pytest.raises(ValueError, match="Conflicting nominal contracts at root"):
        legacy_call(discover_contracts, program, infer=True)


def test_class_annotated_occurrence_and_child_return_must_not_conflict():
    class Parent(dspy.Module):
        signature = Contract
        child: Annotated[dspy.Module, OtherContract]

        def __init__(self):
            super().__init__()
            self.child = Declared()

        def forward(self, x):
            raise AssertionError("Conflicting child declarations must fail before execution")

    with pytest.raises(ValueError, match=r"Conflicting nominal contracts at root\.child"):
        legacy_call(discover_contracts, Parent(), infer=True)


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[dspy.Prediction, Contract, OtherContract],
        Annotated[str, Contract],
        Annotated[dspy.Module, Contract],
        Annotated[list[dspy.Prediction], Contract],
    ],
)
def test_invalid_explicit_return_contracts_fail_clearly(annotation):
    class Program(dspy.Module):
        def forward(self, x):
            raise AssertionError("Invalid return annotation must not execute")

    Program.forward.__annotations__["return"] = annotation
    with pytest.raises(ContractError, match="exactly one signature") as caught:
        discover_contracts(Program(), infer=True, path="root.annotation")
    assert caught.value.path == "root.annotation"


@pytest.mark.parametrize(
    "annotation",
    [
        "Annotated[dspy.Prediction, MissingContract]",
        "'Annotated[dspy.Prediction, MissingContract]'",
    ],
)
def test_unresolvable_intended_return_contract_fails_before_forward(annotation):
    class Program(Forwarder):
        def forward(self, x):
            return self.child(x=x)

    Program.forward.__annotations__["return"] = annotation
    with pytest.raises(ContractError, match="Cannot resolve the declared forward return"):
        discover_contracts(Program(), infer=True)


@pytest.mark.parametrize(
    "annotation",
    [dspy.Prediction, Annotated[dspy.Prediction, "display metadata"], "MissingUnrelatedReturnType"],
)
def test_unrelated_return_annotations_fall_back_to_direct_forward_inference(annotation):
    class Program(Forwarder):
        def forward(self, x):
            return self.child(x=x)

    Program.forward.__annotations__["return"] = annotation
    program = Program()
    assert forward_contract(program, "root") is None
    assert legacy_call(discover_contracts, program, infer=True) == {id(program): Contract, id(program.child): Contract}


def test_class_local_forward_return_reference_resolves_without_execution():
    class Program(dspy.Module):
        contract = Contract

        def forward(self, x) -> "Annotated[dspy.Prediction, contract]":
            raise AssertionError("Class-local contract declaration must not execute")

    program = Program()
    assert legacy_call(discover_contracts, program, infer=True)[id(program)] is Contract


def test_inherited_class_local_forward_return_reference_keeps_declaring_namespace():
    class Parent(dspy.Module):
        contract = Contract

        def forward(self, x) -> "Annotated[dspy.Prediction, contract]":
            raise AssertionError("Inherited contract declaration must not execute")

    class Child(Parent):
        pass

    program = Child()
    assert legacy_call(discover_contracts, program, infer=True)[id(program)] is Contract


@pytest.mark.parametrize("mutual", [False, True])
def test_forwarding_cycles_fail_instead_of_executing_or_recursing_forever(mutual):
    class Cycle(dspy.Module):
        def forward(self, x):
            return self.child(x=x)

    program = Cycle()
    program.child = Cycle() if mutual else program
    if mutual:
        program.child.child = program
    with pytest.raises(ContractError, match="Recursive forwarding") as caught:
        discover_contracts(program, infer=True)
    assert caught.value.path.startswith("root")


def test_known_registered_root_contract_skips_unavailable_source_and_return_metadata():
    namespace = {"dspy": dspy}
    source = "def forward(self, x):\n    raise AssertionError('Registered implementation must not execute')\n"
    exec(compile(source, "<registered-implementation>", "exec"), namespace)
    namespace["forward"].__annotations__["return"] = "Annotated[dspy.Prediction, MissingContract]"
    module_type = type("RegisteredImplementation", (dspy.Module,), {"forward": namespace["forward"]})
    program = module_type()
    assert discover_contracts(program, infer=True, root_contract=Contract) == {id(program): Contract}
    with pytest.raises(ContractError, match="Cannot resolve"):
        discover_contracts(program, infer=True)


def test_known_registered_root_does_not_hide_unknown_child_contract():
    class Unknown(dspy.Module):
        def forward(self, x):
            raise AssertionError("Unknown selected child must never execute")

    program = Forwarder()
    program.child = Unknown()
    with pytest.raises(ContractError, match=r"root::registered\.child"):
        discover_contracts(program, infer=True, root_contract=Contract, path="root::registered")


def test_signature_property_is_not_executed_when_delegation_establishes_contract():
    class Program(Forwarder):
        def __init__(self):
            super().__init__()
            self.property_calls = 0

        @property
        def signature(self):
            self.property_calls += 1
            raise AssertionError("Static contract lookup must not evaluate signature properties")

    program = Program()
    assert get_contract(program) is None
    assert legacy_call(discover_contracts, program, infer=True)[id(program)] is Contract
    assert program.property_calls == 0


@pytest.mark.parametrize("kind", ["classmethod", "staticmethod", "property"])
def test_nonordinary_forward_descriptors_are_not_used_as_return_contracts_or_executed(kind):
    if kind == "classmethod":

        class Program(dspy.Module):
            @classmethod
            def forward(cls, x) -> Annotated[dspy.Prediction, Contract]:
                raise AssertionError("Classmethod forward must not execute")

    elif kind == "staticmethod":

        class Program(dspy.Module):
            @staticmethod
            def forward(x) -> Annotated[dspy.Prediction, Contract]:
                raise AssertionError("Static forward must not execute")

    else:

        class Program(dspy.Module):
            @property
            def forward(self):
                raise AssertionError("Forward property must not execute")

    program = Program()
    assert forward_contract(program, "root") is None
    with pytest.raises(ContractError, match="ordinary synchronous"):
        discover_contracts(program, infer=True)
