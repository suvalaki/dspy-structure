"""Historical helper locations warn and preserve the canonical implementation."""

from types import SimpleNamespace

import dspy
import pytest

import dspy_structure.registry as registry_module
from dspy_structure.errors import LegacyAPIWarning
from dspy_structure.module_state import state_items, strict_copy


@pytest.mark.parametrize("name,canonical", [("strict_copy", strict_copy), ("_state_items", state_items)])
def test_legacy_registry_helper_lookup_warns_and_returns_same_function(name, canonical):
    with pytest.warns(LegacyAPIWarning, match=r"dspy_structure\.module_state"):
        compatibility = getattr(registry_module, name)
    assert compatibility is canonical


def test_legacy_copy_function_preserves_state_isolation():
    with pytest.warns(LegacyAPIWarning, match=r"registry\.strict_copy"):
        copy = registry_module.strict_copy
    original = dspy.Module()
    original.state = ["original"]
    cloned = copy(original)
    cloned.state.append("copy")
    assert original.state == ["original"]
    assert cloned.state == ["original", "copy"]


def test_legacy_state_enumeration_keeps_physical_state_behavior():
    with pytest.warns(LegacyAPIWarning, match=r"registry\._state_items"):
        items = registry_module._state_items
    state = SimpleNamespace(value=[1, 2])
    assert dict(items(state)) == {"value": [1, 2]}


def test_unknown_registry_attribute_remains_an_attribute_error(recwarn):
    with pytest.raises(AttributeError, match="no attribute"):
        _ = registry_module.missing_helper
    assert not recwarn.list
