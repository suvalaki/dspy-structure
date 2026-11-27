"""Small shared recipe record; execution remains native DSPy and Optuna."""

from collections.abc import Callable
from dataclasses import dataclass

import dspy

from dspy_structure import ComponentRegistry


@dataclass(frozen=True)
class Recipe:
    """A task's explicit implementation portfolio and complete reference selections.

    Args:
        name: Dataset/CLI identifier.
        title: Human-readable task name.
        registry: Isolated, fully populated candidate registry.
        student: Ordinary native module with the task's nominal root contract.
        metric: Deterministic example/prediction score in the interval zero to one.
        metric_name: Label for interpreting native Evaluate percentage scores.
        references: Complete active parameter maps for direct and hierarchical baselines.
        topology: Human-readable reference trees and strategy explanations.
    """

    name: str
    title: str
    registry: ComponentRegistry
    student: dspy.Module
    metric: Callable
    metric_name: str
    references: dict[str, dict[str, str]]
    topology: dict[str, str]
