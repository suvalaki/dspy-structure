"""Nominal generic contracts for ordinary native DSPy composite modules."""

from types import get_original_bases
from typing import Any, Generic, TypeVar, get_args, get_origin

import dspy

S = TypeVar("S", bound=dspy.Signature)


class TypedModule(dspy.Module, Generic[S]):
    """Declare a native composite's exact external signature in its class bases.

    Subclass ``TypedModule[YourSignature]`` and implement ordinary DSPy forward
    behavior. The type parameter asserts the external contract; it does not check
    behavior, synthesize a signature, invoke a model, or change execution. Native
    callbacks, copying, compilation flags and serialization are inherited intact.

    Enroll implementation classes/dependencies with Registry.register and their
    explicit constructor adapters with Registry.adapter. Inheritance alone
    does not enroll a class or construct its child strategies.

    Generic intermediate classes are supported. Before registration, their runtime
    class must bind the signature to one concrete nominal DSPy signature class.
    Instantiate a concrete subclass: ``TypedModule[YourSignature]()`` itself has
    the unresolved runtime class TypedModule, and instance ``__orig_class__`` is
    deliberately not used to recover declarations.

    Args:
        callbacks: Optional native DSPy callbacks, forwarded by the inherited
            ``dspy.Module`` initializer. The default is None.
    """


def _substitute(value: Any, environment: dict[TypeVar, Any]) -> Any:
    seen = set()
    while isinstance(value, TypeVar) and value in environment and value not in seen:
        seen.add(value)
        value = environment[value]
    return value


def typed_contract(module_or_class: Any) -> type[dspy.Signature] | None:
    """Read a generic nominal contract without constructing or executing modules.

    Args:
        module_or_class: Existing module, module class, or parametrized class
            alias to inspect. Concrete inherited generic bindings are resolved
            through public original-base and typing introspection APIs.

    Returns:
        The exact declared signature class, or None for non-TypedModule values.
        Repeated diamond declarations of that same nominal class are valid.

    Raises:
        TypeError: A TypedModule has an unresolved/missing type parameter, a
            non-signature parameter, or conflicting nominal generic declarations.
    """
    origin = get_origin(module_or_class)
    cls = origin if origin is not None else module_or_class
    if not isinstance(cls, type):
        cls = type(module_or_class)
    if not issubclass(cls, TypedModule):
        return None
    contracts: list[type[dspy.Signature]] = []

    def visit(current: type, environment: dict[TypeVar, Any]) -> None:
        if current is TypedModule:
            signature = _substitute(S, environment)
            if isinstance(signature, TypeVar):
                raise TypeError(
                    "TypedModule requires a concrete nominal DSPy signature; generic parameter is unresolved"
                )
            if not isinstance(signature, type) or not issubclass(signature, dspy.Signature):
                raise TypeError("TypedModule generic contract must be a native DSPy Signature class")
            contracts.append(signature)
            return
        for base in get_original_bases(current):
            base_origin = get_origin(base) or base
            if not isinstance(base_origin, type) or not issubclass(base_origin, TypedModule):
                continue
            bindings = dict(environment)
            for parameter, argument in zip(base_origin.__parameters__, get_args(base), strict=False):
                bindings[parameter] = _substitute(argument, environment)
            visit(base_origin, bindings)

    environment = dict(zip(cls.__parameters__, get_args(module_or_class), strict=False))
    visit(cls, environment)
    signature = contracts[0]
    if any(other is not signature for other in contracts[1:]):
        raise TypeError("TypedModule inherits conflicting nominal DSPy signature contracts")
    return signature
