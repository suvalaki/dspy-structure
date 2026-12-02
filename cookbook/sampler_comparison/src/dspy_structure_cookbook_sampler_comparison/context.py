"""Explicit AG News composition of reusable core decision middleware.

Construction of this tuple performs no model calls. Every optional example is
drawn from the supplied selection partition; the heldout partition is not an
argument to this module. Code and observation enrichment are explicit settings.
"""

from collections.abc import Sequence

import dspy
from pydantic import JsonValue, TypeAdapter

from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ContractExamples,
    DecisionMiddleware,
    ExcludeEvaluated,
    ImplementationCode,
    ImplementationContext,
    ObjectiveContext,
    TaskContext,
    TrialHistory,
    TrialObservations,
)
from dspy_structure_cookbook.data import normalize_label, prediction_answer
from dspy_structure_cookbook_ag_news.comparison import ComparisonPortfolio, implementation_details
from dspy_structure_cookbook_ag_news.data import LABELS
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings


def middleware_names(settings: ComparisonSettings) -> tuple[str, ...]:
    """Describe the ordered experimental condition without loading code or data."""
    names = [
        "ArchitectureContext",
        "ExcludeEvaluated",
        "ContractContext",
        "ObjectiveContext",
        "TaskContext",
        "ImplementationContext",
        "TrialHistory",
    ]
    if settings.evidence.examples:
        names.append("ContractExamples")
    if settings.evidence.observations or settings.evidence.error_examples:
        names.append("TrialObservations")
    if settings.evidence.code:
        names.append("ImplementationCode")
    return tuple(names)


def make_middleware(
    settings: ComparisonSettings, portfolio: ComparisonPortfolio, selection: Sequence[dspy.Example]
) -> tuple[DecisionMiddleware, ...]:
    """Build an ordinary ordered tuple; no custom pipeline or DSPy adapter."""
    stages: list[DecisionMiddleware] = [
        ArchitectureContext(portfolio.architectures),
        ExcludeEvaluated(),
        ContractContext(),
        ObjectiveContext(
            metric="accuracy",
            scale=(0, 100),
            description="Percentage of selection articles classified into their correct AG News category.",
        ),
        TaskContext(
            {
                "name": "AG News article classification",
                "labels": list(LABELS),
                "rubric": {
                    "world": "Politics, diplomacy and international affairs.",
                    "sports": "Competitive sports, results and athletes.",
                    "business": "Commerce, companies, finance and markets.",
                    "science_technology": "Scientific findings, research and technical advances.",
                },
                "task_model": settings.task.model,
                "selection_size": len(selection),
                "portfolio": "39 fixed compositions: 3 direct, 12 evidence/classify, 24 evidence/classify/review.",
                "selection_scope": "Choose one complete fixed architecture evaluated across all selection articles.",
                "interpretation": "Scores measure complete architectures; Random/TPE remain native and may repeat.",
            }
        ),
        ImplementationContext(implementation_details()),
        TrialHistory(recent=settings.history, include_best=True),
    ]
    if settings.evidence.examples:
        # Task examples illustrate the root execution contract. They are not
        # demonstrations asserting which implementation the sampler should pick.
        examples = [
            {
                "inputs": {"context": row.context[:500], "question": row.question[:240]},
                "outputs": {"answer": row.answer},
                "context_truncated": len(row.context) > 500,
                "partition": "selection",
            }
            for row in selection[: settings.evidence.examples]
        ]
        stages.append(ContractExamples({portfolio.root_signature: examples}, limit=settings.evidence.examples))
    if settings.evidence.observations or settings.evidence.error_examples:
        keys = ["per_label_accuracy", "confusion_counts"] if settings.evidence.observations else []
        if settings.evidence.error_examples:
            keys.append("mistakes")
        stages.append(TrialObservations(keys=keys, limit=settings.history))
    if settings.evidence.code:
        stages.append(
            ImplementationCode(
                registry=portfolio.component_registry, max_chars_per_component=settings.evidence.code_chars
            )
        )
    return tuple(stages)


class SelectionObservations:
    """Collect bounded evidence from metric calls already made by native Evaluate."""

    def __init__(self, *, error_examples: int):
        self.error_examples = error_examples
        self.counts = dict.fromkeys(LABELS, 0)
        self.scores = dict.fromkeys(LABELS, 0.0)
        self.confusion: dict[str, dict[str, int]] = {label: {} for label in LABELS}
        self.mistakes: list[JsonValue] = []

    def observe(self, example: dspy.Example, prediction: dspy.Prediction, score: float) -> None:
        """Record one selection result; never invoke the model or metric."""
        expected = example.answer
        predicted = normalize_label(prediction_answer(prediction))
        category = predicted if predicted in LABELS else "invalid"
        self.counts[expected] += 1
        self.scores[expected] += score
        self.confusion[expected][category] = self.confusion[expected].get(category, 0) + 1
        if score == 0 and len(self.mistakes) < self.error_examples:
            self.mistakes.append(
                {
                    "context": example.context[:500],
                    "context_truncated": len(example.context) > 500,
                    "prediction": predicted[:80],
                    "expected_answer": expected,
                    "partition": "selection",
                }
            )

    def result(self) -> dict[str, JsonValue]:
        """Keep unobserved classes null, with explicit selection denominators."""
        result: dict[str, object] = {
            "per_label_accuracy": {
                label: {"count": count, "accuracy_percent": 100 * self.scores[label] / count if count else None}
                for label, count in self.counts.items()
            },
            "confusion_counts": self.confusion,
        }
        if self.error_examples:
            result["mistakes"] = self.mistakes
        return TypeAdapter(dict[str, JsonValue]).validate_python(result, strict=True)
