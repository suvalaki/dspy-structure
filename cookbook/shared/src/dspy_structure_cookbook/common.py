"""Small shared recipe record; execution remains native DSPy and Optuna."""

from collections.abc import Callable
from dataclasses import dataclass, field

import dspy

from dspy_structure import ComponentRegistry
from dspy_structure_cookbook.data import DatasetSpec, load_splits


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
        dataset: Recipe-owned pinned dataset and row conversion contract.
        extra_metrics: Additional named per-row metrics, reported separately from the objective.
    """

    name: str
    title: str
    registry: ComponentRegistry
    student: dspy.Module
    metric: Callable[..., float]
    metric_name: str
    references: dict[str, dict[str, str]]
    topology: dict[str, str]
    dataset: DatasetSpec | None = None
    extra_metrics: dict[str, Callable[..., float]] = field(default_factory=dict)

    def load_splits(self, *, selection_size=12, test_size=24, seed=7):
        """Load only this recipe's explicit dataset using shared partitioning mechanics."""
        if self.dataset is None:
            raise ValueError("This recipe does not declare a dataset contract")
        return load_splits(self.dataset, selection_size=selection_size, test_size=test_size, seed=seed)
