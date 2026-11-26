"""Canonical contracts remain clean while explicit compatibility routes warn."""

import importlib
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Annotated

import dspy
import pytest

from dspy_structure import ContractError, LegacyAPIWarning, ModuleChoice, TypedModule
from dspy_structure.discovery import attribute_contracts, discover_contracts, forward_contract, get_contract
from dspy_structure.errors import warn_legacy


class Contract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class OtherContract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Typed(TypedModule[Contract]):
    def forward(self, x):
        raise AssertionError("Contract lookup must not execute forward")


def test_canonical_error_and_warning_types_have_explicit_arguments():
    error = ContractError("root.child", "contract unavailable")
    assert isinstance(error, ValueError)
    assert error.path == "root.child"
    assert error.reason == "contract unavailable"
    assert "TypedModule[Signature]" in str(error)
    assert "Annotated" not in str(error)
    warning = LegacyAPIWarning("migration guidance")
    assert isinstance(warning, DeprecationWarning)
    assert warning.message == "migration guidance"


def test_warning_helper_is_actionable_and_points_at_application_caller():
    with pytest.warns(LegacyAPIWarning, match="Old contract.*next breaking release.*TypedModule") as caught:
        warn_legacy("Old contract", "TypedModule[Signature]")
    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()
    assert caught[0].lineno > 0


def test_native_predict_choice_and_typed_contracts_never_warn():
    native = dspy.Predict(Contract)
    explicit = ModuleChoice(Contract)
    typed = Typed()
    with warnings.catch_warnings():
        warnings.simplefilter("error", LegacyAPIWarning)
        assert get_contract(native) is Contract
        assert get_contract(explicit) is Contract
        assert get_contract(typed) is Contract
        assert discover_contracts(typed, infer=True) == {id(typed): Contract}


def test_composite_signature_compatibility_warns_without_mutating_module():
    class Composite(dspy.Module):
        signature = Contract

    module = Composite()
    state = dict(vars(module))
    with pytest.warns(LegacyAPIWarning, match=r"Composite \.signature.*TypedModule") as caught:
        assert get_contract(module) is Contract
    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()
    assert vars(module) == state


@pytest.mark.parametrize("conflicting", [False, True])
def test_typed_and_legacy_signature_duplicates_warn_and_preserve_nominal_validation(conflicting):
    class Composite(Typed):
        signature = OtherContract if conflicting else Contract

    with pytest.warns(LegacyAPIWarning, match=r"Composite \.signature"):
        if conflicting:
            with pytest.raises(ValueError, match="conflicting nominal"):
                get_contract(Composite())
        else:
            assert get_contract(Composite()) is Contract


def test_parent_annotated_contract_compatibility_warns_when_signature_is_used():
    class Composite(dspy.Module):
        child: Annotated[dspy.Module, Contract]

        def __init__(self):
            super().__init__()
            self.child = dspy.Module()

    with pytest.warns(LegacyAPIWarning, match="Parent Annotated.*TypedModule"):
        assert attribute_contracts(Composite()) == {"child": Contract}


def test_annotated_forward_return_compatibility_warns_without_executing_forward():
    class Composite(dspy.Module):
        def forward(self, x) -> Annotated[dspy.Prediction, Contract]:
            raise AssertionError("Return contract lookup must not execute forward")

    with pytest.warns(LegacyAPIWarning, match="Annotated forward return.*TypedModule"):
        assert forward_contract(Composite(), "root") is Contract


def test_inherited_class_local_return_alias_keeps_legacy_contract_and_warns():
    class Base(dspy.Module):
        ReturnContract = Annotated[dspy.Prediction, Contract]

        def forward(self, x):
            raise AssertionError("Contract lookup must not execute forward")

    Base.forward.__annotations__["return"] = "ReturnContract"

    class Composite(Base):
        pass

    with pytest.warns(LegacyAPIWarning, match="Annotated forward return.*TypedModule"):
        assert forward_contract(Composite(), "root") is Contract


def test_unrelated_signature_and_annotation_metadata_stay_silent():
    class Composite(dspy.Module):
        signature = "x -> y"
        label: Annotated[str, "display metadata"]

        def forward(self, x) -> Annotated[dspy.Prediction, "display metadata"]:
            raise AssertionError("Metadata lookup must not execute forward")

    Composite.__annotations__["client"] = "UnavailableUnrelatedClient"
    with warnings.catch_warnings():
        warnings.simplefilter("error", LegacyAPIWarning)
        module = Composite()
        assert get_contract(module) is None
        assert attribute_contracts(module) == {}
        assert forward_contract(module, "root") is None


def test_successful_static_fallback_warns_with_canonical_recovery_guidance():
    class Composite(dspy.Module):
        def __init__(self):
            super().__init__()
            self.child = dspy.Predict(Contract)

        def forward(self, x):
            return self.child(x=x)

    module = Composite()
    with pytest.warns(LegacyAPIWarning, match="Static forwarding contract inference.*TypedModule") as caught:
        assert discover_contracts(module, infer=True)[id(module)] is Contract
    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()


def test_failed_static_fallback_raises_canonical_error_without_success_warning():
    class Composite(dspy.Module):
        def forward(self, x):
            return dspy.Prediction(y=x + 1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", LegacyAPIWarning)
        with pytest.raises(ContractError, match="root"):
            discover_contracts(Composite(), infer=True)


def test_old_static_error_module_path_is_a_warned_identity_alias():
    with pytest.warns(LegacyAPIWarning, match="static_inference.StaticInferenceError.*ContractError"):
        from dspy_structure.static_inference import StaticInferenceError

    assert StaticInferenceError is ContractError
    with pytest.raises(AttributeError):
        _ = importlib.import_module("dspy_structure.static_inference").unknown_error


def test_old_public_error_alias_warns_without_reentering_canonical_exports():
    import dspy_structure

    with pytest.warns(LegacyAPIWarning, match="StaticInferenceError.*ContractError") as caught:
        from dspy_structure import StaticInferenceError

    assert StaticInferenceError is ContractError
    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()
    assert "StaticInferenceError" not in dspy_structure.__all__
    assert "StaticInferenceError" not in dir(dspy_structure)


def test_canonical_compile_does_not_load_any_legacy_contract_parser():
    script = """
import sys
import warnings
import dspy
from dspy_structure import LegacyAPIWarning, StructuralOptimizer, TypedModule, register

warnings.simplefilter("error", LegacyAPIWarning)

class ChildContract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()

class RootContract(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()

@register(id="canonical-leaf")
class Leaf(TypedModule[ChildContract]):
    def forward(self, x):
        return dspy.Prediction(y=x + 1)

class Root(TypedModule[RootContract]):
    def __init__(self):
        super().__init__()
        self.child = dspy.Predict(ChildContract)

    def forward(self, x) -> dspy.Prediction:
        return self.child(x=x)

data = [dspy.Example(x=1, y=2).with_inputs("x")]
optimizer = StructuralOptimizer(metric=lambda example, prediction: example.y == prediction.y, max_full_evals=1)
compiled = optimizer.compile(Root(), trainset=data)
assert compiled(x=4).y == 5
for name in ("dspy_structure.static_inference", "dspy_structure.legacy_contracts", "dspy_structure.annotations"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=30)
