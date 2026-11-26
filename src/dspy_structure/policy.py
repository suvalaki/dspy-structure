"""Small opt-out metadata attached to otherwise ordinary native DSPy modules."""

from typing import TypeVar

import dspy

from dspy_structure.choice import ModuleChoice
from dspy_structure.module_state import instance_state

ModuleT = TypeVar("ModuleT", bound=dspy.Module)
_FIXED_ATTRIBUTE = "_dspy_structure_fixed"


def fixed(module: ModuleT, *, descend: bool = True) -> ModuleT:
    """Preserve this implementation while optionally resolving its descendants.

    This returns the same native module and attaches only private Boolean policy
    metadata. It does not wrap execution, copy the module, infer a contract or
    construct registered alternatives. Normal native copying and serialization
    carry the marker into compiled programs.

    Args:
        module: Existing native DSPy module whose own implementation stays fixed.
        descend: True, the default, still discovers and resolves eligible child
            modules. False treats the subtree as an opaque atomic implementation.

    Returns:
        The same module object, with its structural opt-out recorded.

    Raises:
        TypeError: The value is not a native DSPy module or descend is not bool.
        ValueError: An explicit ModuleChoice is supplied. Resolve it or restrict
            its candidates instead; an unresolved placeholder cannot execute.
    """
    if not isinstance(module, dspy.Module):
        raise TypeError("fixed requires a native DSPy Module")
    if not isinstance(descend, bool):
        raise TypeError("descend must be a boolean")
    if isinstance(module, ModuleChoice):
        raise ValueError("fixed cannot mark an explicit ModuleChoice; resolve it or restrict its candidates")
    instance_state(module)[_FIXED_ATTRIBUTE] = descend
    return module


def _fixed_policy(module: dspy.Module) -> bool | None:
    """Return descend policy, or None for an ordinary unmarked module."""
    value = instance_state(module).get(_FIXED_ATTRIBUTE)
    if value is not None and not isinstance(value, bool):
        raise TypeError("Invalid fixed module policy metadata")
    return value
