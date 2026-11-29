"""Explicit convenience catalog for running several separately installed recipes.

The shared library does not depend on or import recipe packages at import time.
Single-recipe libraries pass their own Recipe directly to the native runner.
"""

from importlib import import_module

TASK_NAMES = ("sst2", "ag_news", "boolq", "gsm8k", "squad")


def _module(name, suffix):
    if name not in TASK_NAMES:
        raise ValueError(f"Unknown cookbook task: {name!r}; choose one of {', '.join(TASK_NAMES)}")
    return import_module(f"dspy_structure_cookbook_{name}.{suffix}")


def dataset_for(name):
    """Load one explicitly named recipe's dataset contract without building a portfolio."""
    return _module(name, "data").DATASET


def metric_for(name):
    """Load one recipe's metric without loading datasets or constructing candidates."""
    return _module(name, "data").metric


def build_recipe(name):
    """Build one explicitly named recipe, with no package scanning or global enrollment."""
    return _module(name, "recipe").build()
