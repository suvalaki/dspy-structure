"""The supported extension surface stays small and explicit."""

import dspy_structure


def test_exact_public_surface_has_no_old_optimizer_or_configuration_facade():
    assert set(dspy_structure.__all__) == {"Registry", "Build", "TypedModule", "DecisionSampler"}
    for name in dspy_structure.__all__:
        assert getattr(dspy_structure, name) is not None
    for removed in ("StructuralOptimizer", "ModuleChoice", "ComponentRegistry", "configure", "register", "fixed"):
        assert not hasattr(dspy_structure, removed)
