"""DSPy structural implementation selection, with lazy optimization imports."""

from importlib import import_module

from dspy_structure.choice import ModuleChoice
from dspy_structure.registry import ComponentRegistry, ComponentSpec
from dspy_structure.typed_module import TypedModule

__all__ = [
    "ComponentRegistry",
    "ComponentSpec",
    "ModuleChoice",
    "TypedModule",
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
    "StaticInferenceError",
]


def __dir__() -> list[str]:
    """Expose lazy public classes to help(), pydoc and editor introspection."""
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str):
    modules = {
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
        "StaticInferenceError": "static_inference",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"dspy_structure.{modules[name]}"), name)
    globals()[name] = value
    return value
