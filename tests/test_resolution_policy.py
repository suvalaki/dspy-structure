"""Fixed native implementations, pure replay and current semantic graph state."""

from typing import get_type_hints

import dspy
import optuna
import pytest

import dspy_structure.registry as registry_module
from dspy_structure import ComponentRegistry, ModuleChoice, TypedModule, fixed, resolve_program
from dspy_structure.decisions import DecisionSpec
from dspy_structure.errors import LegacyAPIWarning
from dspy_structure.middleware import ContextEnvironment
from dspy_structure.policy import _fixed_policy
from dspy_structure.resolver import has_choices, resolve


class Value(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Envelope(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Leaf(TypedModule[Value]):
    def forward(self, x):
        return dspy.Prediction(y=x + 1)


class Nested(TypedModule[Value]):
    def __init__(self):
        super().__init__()
        self.implementation = fixed(Leaf())

    def forward(self, x):
        return self.implementation(x=x)


class Parent(TypedModule[Envelope]):
    def __init__(self):
        super().__init__()
        self.child = dspy.Predict(Value)

    def forward(self, x):
        return self.child(x=x)


def registry():
    result = ComponentRegistry()
    result.register(Value, Leaf, id="leaf")
    result.register(Value, Nested, id="nested")
    return result


def test_fixed_root_preserves_self_and_discovers_children():
    source = fixed(Parent())
    components = registry()
    components.register(Envelope, Parent, id="parent")
    result = resolve_program(source, params={"root.a:child": "nested"}, registry=components)
    assert isinstance(result, Parent)
    assert isinstance(result.child, Nested)
    assert result(x=3).y == 4
    assert _fixed_policy(result) is True
    assert isinstance(source.child, dspy.Predict)
    assert has_choices(source, components.snapshot(), auto_discover=True)


def test_recursive_contract_stops_at_fixed_leaf_and_keeps_aliases():
    source = fixed(dspy.Module())
    source.child = dspy.Predict(Value)
    source.alias = source.child
    source.sequence = (source.child,)
    snapshot = registry().snapshot()
    result = resolve(
        source,
        snapshot,
        optuna.trial.FixedTrial({"root.a:child": "nested"}),
        auto_discover=True,
    )
    assert result.program.child is result.program.alias is result.program.sequence[0]
    assert result.occurrences["root.a:alias"] == "root.a:child"
    assert result.occurrences["root.a:sequence.i:0"] == "root.a:child"
    assert result.selections == {"root.a:child": "nested"}
    assert result.program.child(x=5).y == 6


def test_opaque_subtree_retains_native_children_without_requiring_a_contract():
    class Opaque(dspy.Module):
        def __init__(self):
            super().__init__()
            self.child = dspy.Predict(Value)

        def forward(self, x):
            return dspy.Prediction(y=x * 7)

    source = fixed(Opaque(), descend=False)
    assert not has_choices(source, registry().snapshot(), auto_discover=True)
    result = resolve_program(source, params={}, registry=registry())
    assert isinstance(result.child, dspy.Predict)
    assert result(x=3).y == 21
    assert _fixed_policy(result) is False


def test_fixed_unknown_root_still_analyzes_its_children():
    root = fixed(dspy.Module())
    root.child = dspy.Predict(Value)
    result = resolve_program(root, params={"root.a:child": "leaf"}, registry=registry())
    assert isinstance(result.child, Leaf)


@pytest.mark.parametrize("descend", [True, False])
def test_fixed_rejects_explicit_placeholder(descend):
    with pytest.raises(ValueError, match="explicit ModuleChoice"):
        fixed(ModuleChoice(Value), descend=descend)


def test_opaque_subtree_cannot_hide_explicit_placeholder():
    root = fixed(dspy.Module(), descend=False)
    root.child = ModuleChoice(Value)
    with pytest.raises(ValueError, match="unresolved ModuleChoice"):
        resolve_program(root, params={}, registry=registry())
    with pytest.raises(ValueError, match="unresolved ModuleChoice"):
        has_choices(root, registry().snapshot(), auto_discover=True)


def test_alias_cannot_cross_an_opaque_boundary():
    root = fixed(dspy.Module())
    root.child = dspy.Predict(Value)
    root.opaque = fixed(dspy.Module(), descend=False)
    root.opaque.child = root.child
    with pytest.raises(ValueError, match="alias crosses an opaque"):
        resolve_program(root, params={"root.a:child": "leaf"}, registry=registry())


def test_fixed_marker_and_unchanged_resolution_do_not_invoke_application_setters():
    class Cached(dspy.Module):
        def __init__(self):
            super().__init__()
            self.payload = [1, 2]
            self.assignments = 0

        def __setattr__(self, name, value):
            if "assignments" in self.__dict__ and name in {"payload", "_dspy_structure_fixed"}:
                self.__dict__["assignments"] += 1
            super().__setattr__(name, value)

    source = Cached()
    assert fixed(source) is source
    assert source.assignments == 0
    result = resolve_program(source, params={}, registry=ComponentRegistry())
    assert result.assignments == 0
    assert result.payload == [1, 2]
    assert result.payload is not source.payload


def test_current_semantic_structure_includes_new_candidate_descendants():
    class Staged(dspy.Module):
        def __init__(self):
            super().__init__()
            self.inner = ModuleChoice(Value, candidates=["leaf"])
            self.visible_sibling = fixed(Leaf())

    components = registry()
    components.register(Value, Staged, id="staged")
    metadata = []
    resolve(
        ModuleChoice(Value),
        components.snapshot(),
        optuna.trial.FixedTrial({"root": "staged", "root::staged.a:inner": "leaf"}),
        decision_sink=metadata.append,
    )
    assert metadata[0].visible_structure["modules"] == ["self"]
    assert metadata[1].visible_structure["modules"] == ["self", "self.inner", "self.visible_sibling"]
    assert metadata[1].visible_structure["selections"] == {"root": "staged"}


@pytest.mark.parametrize(
    "container,suffix,module_path",
    [
        (lambda child: child, "", "self.group"),
        (lambda child: [child], ".i:0", "self.group[0]"),
        (lambda child: (child,), ".i:0", "self.group[0]"),
        (lambda child: {"child": child}, ".k:s:child", "self.group[child]"),
    ],
)
def test_semantic_graph_installs_candidates_in_each_supported_reference(container, suffix, module_path):
    class Staged(dspy.Module):
        def __init__(self):
            super().__init__()
            self.inner = ModuleChoice(Value, candidates=["leaf"])

    components = registry()
    components.register(Value, Staged, id="staged")
    source = dspy.Module()
    source.group = container(ModuleChoice(Value, candidates=["staged"]))
    metadata = []
    name = "root.a:group" + suffix
    resolve(
        source,
        components.snapshot(),
        optuna.trial.FixedTrial({name: "staged", name + "::staged.a:inner": "leaf"}),
        decision_sink=metadata.append,
    )
    assert module_path + ".inner" not in metadata[0].visible_structure["modules"]
    assert module_path + ".inner" in metadata[1].visible_structure["modules"]


def test_fixed_policy_survives_native_save_and_load(tmp_path):
    source = fixed(Nested(), descend=False)
    path = tmp_path / "program"
    source.save(path, save_program=True)
    loaded = dspy.load(path, allow_pickle=True)
    assert isinstance(loaded, Nested)
    assert _fixed_policy(loaded) is False
    assert _fixed_policy(loaded.implementation) is True
    assert loaded(x=3).y == 4


def test_manual_placeholders_remain_explicit_beneath_fixed_self():
    source = fixed(dspy.Module())
    source.child = ModuleChoice(Value, candidates=["leaf"])
    result = resolve_program(source, params={"root.a:child": "leaf"}, registry=registry(), auto_discover=False)
    assert isinstance(result.child, Leaf)


def test_alias_installation_cannot_hide_an_unsupported_dictionary_key():
    source = dspy.Module()
    source.child = ModuleChoice(Value)
    source.unsupported = {True: source.child}
    with pytest.raises(TypeError, match="string or integer keys"):
        resolve_program(source, params={"root.a:child": "leaf"}, registry=registry(), auto_discover=False)


def test_pure_replay_uses_frozen_snapshot_and_exact_active_parameters():
    components = registry()
    snapshot = components.snapshot()
    components.clear()
    result = resolve_program(dspy.Predict(Value), params={"root": "leaf"}, registry=snapshot)
    assert result(x=2).y == 3
    with pytest.raises(ValueError, match="extra or inactive"):
        resolve_program(dspy.Predict(Value), params={"root": "leaf", "inactive": "leaf"}, registry=snapshot)
    with pytest.raises(ValueError, match="not found"):
        resolve_program(dspy.Predict(Value), params={}, registry=snapshot)
    with pytest.raises(ValueError, match="not in"):
        resolve_program(dspy.Predict(Value), params={"root": "missing"}, registry=snapshot)


def test_pure_replay_defaults_to_current_package_registry(monkeypatch):
    components = registry()
    monkeypatch.setattr(registry_module, "_default_registry", components)
    result = resolve_program(dspy.Predict(Value), params={"root": "leaf"})
    assert result(x=8).y == 9


def test_public_decision_metadata_is_neutral_and_runtime_introspectable():
    assert get_type_hints(ContextEnvironment)["decision"] is DecisionSpec


def test_old_decision_record_import_warns_and_preserves_identity():
    import dspy_structure.resolver as resolver

    with pytest.warns(LegacyAPIWarning, match="resolver.DecisionSpec.*dspy_structure.decisions.DecisionSpec"):
        from dspy_structure.resolver import DecisionSpec as CompatibilityDecisionSpec

    assert DecisionSpec is CompatibilityDecisionSpec
    with pytest.raises(AttributeError, match="no attribute"):
        _ = resolver.unknown_record


@pytest.mark.parametrize("module,descend", [(object(), True), (Leaf(), 1)])
def test_invalid_fixed_arguments(module, descend):
    with pytest.raises(TypeError):
        fixed(module, descend=descend)


@pytest.mark.parametrize("kwargs", [{"registry": object()}, {"params": []}, {"auto_discover": 1}])
def test_invalid_pure_replay_arguments(kwargs):
    arguments = {"params": {}, "registry": ComponentRegistry(), **kwargs}
    with pytest.raises(TypeError):
        resolve_program(fixed(Leaf()), **arguments)


def test_invalid_private_marker_rejected():
    source = Leaf()
    source.__dict__["_dspy_structure_fixed"] = "yes"
    with pytest.raises(TypeError, match="Invalid fixed"):
        _fixed_policy(source)
