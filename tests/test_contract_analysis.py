"""Boundary pruning, nominal conflict consistency and nonexecuting discovery."""

from typing import Annotated, Generic, TypeVar

import dspy
import pytest

from dspy_structure import TypedModule
from dspy_structure.discovery import _analyze_contracts, attribute_contracts, discover_contracts, forward_contract
from dspy_structure.errors import ContractError, LegacyAPIWarning
from dspy_structure.policy import _fixed_policy, fixed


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


class Child(TypedModule[Contract]):
    def forward(self, x):
        raise AssertionError("Contract discovery must not execute task modules")


class Unknown(dspy.Module):
    def forward(self, x):
        result = x + 1
        return dspy.Prediction(y=result)


class Wrapper(dspy.Module):
    def __init__(self):
        super().__init__()
        self.child = Child()

    def forward(self, x):
        return self.child(x=x)


def test_custom_call_invalidates_only_inferred_contracts():
    class RewritingCall(Wrapper):
        def __call__(self, *args, **kwargs):
            raise AssertionError("Custom call must not execute during inference")

    with pytest.raises(ContractError, match="custom __call__"):
        discover_contracts(RewritingCall(), infer=True)


def test_static_delegate_paths_merge_all_declaration_channels_consistently():
    class Contradictory(TypedModule[Contract]):
        def forward(self, x) -> Annotated[dspy.Prediction, OtherContract]:
            raise AssertionError("Conflicting declarations must fail before execution")

    class Holder:
        pass

    class ThroughHolder(dspy.Module):
        def __init__(self, child):
            super().__init__()
            self.holder = Holder()
            self.holder.child = child

        def forward(self, x):
            return self.holder.child(x=x)

    child = Contradictory()
    for module in (child, ThroughHolder(child)):
        with pytest.raises(ValueError, match="Conflicting nominal"):
            legacy_call(discover_contracts, module, infer=True)


def test_unrelated_and_intended_annotation_calls_are_not_executed(monkeypatch):
    events = []

    def dangerous():
        events.append("executed")
        return Contract

    monkeypatch.setitem(globals(), "dangerous", dangerous)

    class Declared(Child):
        pass

    Declared.__annotations__ = {"client": "dangerous()"}
    assert attribute_contracts(Declared()) == {}
    Declared.__annotations__ = {"child": "Annotated[dspy.Module, dangerous()]"}
    with pytest.raises(TypeError, match="Cannot resolve class annotations"):
        attribute_contracts(Declared())

    class ReturnDeclared(dspy.Module):
        def forward(self, x):
            raise AssertionError("Forward must not execute")

    ReturnDeclared.forward.__annotations__["return"] = "Annotated[dspy.Prediction, dangerous()]"
    with pytest.raises(ContractError, match="Cannot resolve"):
        forward_contract(ReturnDeclared(), "root")
    assert events == []


def test_declared_replacement_boundary_prunes_unknown_and_unsafe_interiors():
    accesses = []

    class DynamicState(dspy.Module):
        @property
        def __dict__(self):
            accesses.append("getter")
            return {}

    class Original(TypedModule[Contract]):
        def __init__(self):
            super().__init__()
            self.unknown = Unknown()
            self.unsafe = DynamicState()

    original = Original()
    accesses.clear()
    analysis = _analyze_contracts(original, infer=True, stop_at=lambda module, contract: contract is Contract)
    assert analysis.nodes == (("root", original),)
    assert analysis.contracts == {id(original): Contract}
    assert accesses == []
    with pytest.raises(ContractError):
        discover_contracts(original, infer=True)
    assert accesses == []


def test_inferred_replacement_boundary_does_not_surface_discarded_generic_errors():
    signature_type = TypeVar("signature_type", bound=dspy.Signature)

    class Unresolved(TypedModule[signature_type], Generic[signature_type]):
        pass

    module = Wrapper()
    module.discarded = Unresolved()
    analysis = legacy_call(
        _analyze_contracts, module, infer=True, stop_at=lambda module, contract: contract is Contract
    )
    assert analysis.nodes == (("root", module),)
    assert analysis.contracts[id(module)] is Contract


def test_late_nested_alias_annotation_precedes_canonical_occurrence_inference():
    class Group(dspy.Module):
        second: Annotated[dspy.Module, Contract]

        def __init__(self, child):
            super().__init__()
            self.second = child

    child = Unknown()
    module = fixed(dspy.Module())
    module.first = child
    module.group = fixed(Group(child))
    analysis = legacy_call(
        _analyze_contracts,
        module,
        infer=True,
        stop_at=lambda node, contract: _fixed_policy(node) is None and contract is Contract,
    )
    assert analysis.contracts[id(child)] is Contract
    assert [path for path, _ in analysis.nodes] == ["root", "root.first", "root.group"]


def test_opaque_fixed_node_needs_no_contract_and_never_reads_children():
    accesses = []

    class DynamicState(dspy.Module):
        @property
        def __dict__(self):
            accesses.append("getter")
            return {}

    module = dspy.Module()
    module.child = DynamicState()
    fixed(module, descend=False)
    accesses.clear()
    analysis = _analyze_contracts(module, infer=True)
    assert analysis.nodes == (("root", module),)
    assert analysis.contracts == {}
    assert accesses == []


def test_selected_root_bypasses_replacement_stop_but_opaque_policy_still_wins():
    module = Child()
    module.child = dspy.Predict(OtherContract)
    analysis = _analyze_contracts(module, infer=True, root_contract=Contract, stop_at=lambda module, contract: True)
    assert [path for path, _ in analysis.nodes] == ["root", "root.child"]
    fixed(module, descend=False)
    assert _analyze_contracts(module, infer=True, root_contract=Contract).nodes == (("root", module),)


def test_container_introspection_bypasses_application_iteration_hooks():
    events = []

    class DynamicList(list):
        def __iter__(self):
            events.append("list")
            raise AssertionError("Application iteration must not run during analysis")

    class DynamicDict(dict):
        def items(self):
            events.append("dict")
            raise AssertionError("Application iteration must not run during analysis")

    module = Child()
    child = dspy.Predict(OtherContract)
    module.nodes = DynamicList([DynamicDict(child=child)])
    assert discover_contracts(module, infer=True)[id(child)] is OtherContract
    assert events == []


@pytest.mark.parametrize("kind", ["lookup", "state"])
def test_replaceable_frontier_validates_own_state_before_native_copy(kind):
    from optuna.trial import FixedTrial

    from dspy_structure import ComponentRegistry
    from dspy_structure.resolver import resolve

    events = []

    class DynamicLookup(Child):
        def __getattribute__(self, name):
            if name == "__dict__":
                events.append("lookup")
            return super().__getattribute__(name)

    class DynamicState(Child):
        @property
        def __dict__(self):
            events.append("state")
            return {}

    module = DynamicLookup() if kind == "lookup" else DynamicState()
    registry = ComponentRegistry()
    registry.register(Contract, lambda: events.append("factory") or Child(), id="leaf")
    events.clear()
    with pytest.raises(ContractError, match="static traversal"):
        resolve(module, registry.snapshot(), FixedTrial({"root": "leaf"}), auto_discover=True)
    assert events == []
