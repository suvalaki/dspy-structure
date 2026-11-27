"""DSPy structural implementation selection, with lazy optimization imports."""

from importlib import import_module

from dspy_structure.choice import ModuleChoice
from dspy_structure.configuration import configure, constructor_defaults
from dspy_structure.errors import ContractError, LegacyAPIWarning
from dspy_structure.errors import warn_legacy as _warn_legacy
from dspy_structure.policy import fixed
from dspy_structure.registry import ComponentRegistry, ComponentSpec, get_default_registry, register, registry_scope
from dspy_structure.typed_module import TypedModule

__all__ = [
    "ComponentRegistry",
    "ComponentSpec",
    "ModuleChoice",
    "TypedModule",
    "register",
    "get_default_registry",
    "fixed",
    "configure",
    "constructor_defaults",
    "registry_scope",
    "resolve_program",
    "StructuralOptimizer",
    "DecisionSampler",
    "ScoringStrategy",
    "ScoringResult",
    "ProgramScoring",
    "EvaluationContext",
    "ContextMiddleware",
    "DecisionContext",
    "OptunaHistoryMiddleware",
    "ProgramDescriptionMiddleware",
    "SourceCodeMiddleware",
    "ContractError",
    "LegacyAPIWarning",
]


def __dir__() -> list[str]:
    """Expose lazy public classes to help(), pydoc and editor introspection."""
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str):
    if name == "StaticInferenceError":
        _warn_legacy("StaticInferenceError", "ContractError")
        return ContractError
    modules = {
        "resolve_program": "resolver",
        "StructuralOptimizer": "optimizer",
        "DecisionSampler": "sampler",
        "ScoringStrategy": "scoring",
        "ScoringResult": "scoring",
        "ProgramScoring": "scoring",
        "EvaluationContext": "scoring",
        "ContextMiddleware": "middleware",
        "DecisionContext": "middleware",
        "OptunaHistoryMiddleware": "middleware",
        "ProgramDescriptionMiddleware": "middleware",
        "SourceCodeMiddleware": "middleware",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"dspy_structure.{modules[name]}"), name)
    globals()[name] = value
    return value
