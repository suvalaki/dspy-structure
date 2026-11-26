"""Composable, bounded semantic context assembled from native study history."""

from __future__ import annotations

import copy
import inspect
import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

import optuna

if TYPE_CHECKING:
    from dspy_structure.registry import RegistrySnapshot
    from dspy_structure.resolver import DecisionSpec


@dataclass(frozen=True)
class DecisionContext:
    """Immutable decision contract with namespaced JSON enrichment.

    Core fields contain only immutable strings and tuples. Middleware returns a
    replacement with enriched ``extensions``; the sampler verifies the core.
    ``visible_structure`` is a JSON string, avoiding live module disclosure.
    """

    parameter_id: str
    module_path: str
    signature_name: str
    instructions: str
    fields: tuple[tuple[str, str, str], ...]
    candidate_ids: tuple[str, ...]
    selections: tuple[tuple[str, str], ...]
    visible_structure: str
    objective_description: str
    extensions: dict[str, Any] = field(default_factory=dict)

    def with_extension(self, namespace: str, value: Any) -> DecisionContext:
        """Return independently copied JSON enrichment under a nonempty name."""
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("Extension namespace must be a nonempty string.")
        encoded = json.dumps(value, allow_nan=False)
        return replace(self, extensions={**self.extensions, namespace: json.loads(encoded)})

    def core(self) -> tuple[Any, ...]:
        """Return the immutable action contract for middleware validation."""
        return (
            self.parameter_id,
            self.module_path,
            self.signature_name,
            self.instructions,
            self.fields,
            self.candidate_ids,
            self.selections,
            self.visible_structure,
            self.objective_description,
        )

    def to_json(self, max_chars: int = 65536) -> str:
        """Serialize only the bounded JSON projection sent to the decision LM."""
        projection = {
            "parameter_id": self.parameter_id,
            "module_path": self.module_path,
            "signature": {"name": self.signature_name, "instructions": self.instructions, "fields": self.fields},
            "candidate_ids": self.candidate_ids,
            "selections": dict(self.selections),
            "visible_structure": json.loads(self.visible_structure),
            "objective_description": self.objective_description,
            "extensions": self.extensions,
        }
        encoded = json.dumps(projection, ensure_ascii=False, allow_nan=False)
        if len(encoded) > max_chars:
            raise ValueError(f"Decision context exceeds {max_chars} characters; reduce enrichment.")
        return encoded


class StudyHistory:
    """Read-only query facade over a native Optuna study.

    Returned native FrozenTrials are independent deep copies. This is an API
    boundary for cooperative middleware, not a Python security sandbox.
    """

    def __init__(self, study: optuna.Study):
        self._study = study

    def get_trials(self, *, states=None) -> list[optuna.trial.FrozenTrial]:
        """Read copied native trials without exposing trial mutation methods."""
        return self._study.get_trials(deepcopy=True, states=states)

    @property
    def best_trial(self) -> optuna.trial.FrozenTrial:
        """Read the native best trial as an independent copy."""
        return self._study.best_trial


@dataclass(frozen=True)
class ContextEnvironment:
    """Read-only inputs for enrichment, including only current candidates."""

    study: StudyHistory
    trial: optuna.trial.FrozenTrial
    registry: RegistrySnapshot
    decision: DecisionSpec


class ContextMiddleware(Protocol):
    """Pure enrichment: no sampling, hidden evaluation or study mutation."""

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext: ...


class OptunaHistoryMiddleware:
    """Add recent complete configurations and the best, without duplication."""

    def __init__(self, max_trials: int = 20):
        if isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials <= 0:
            raise ValueError("max_trials must be a positive integer.")
        self.max_trials = max_trials

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        trials = environment.study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        recent = trials[-self.max_trials :]
        if trials:
            best = environment.study.best_trial
            if all(trial.number != best.number for trial in recent):
                recent = [best] + recent
        records = [
            {
                "number": trial.number,
                "params": trial.params,
                "value": trial.value,
                "scoring_observations": trial.user_attrs.get("scoring_observations", {}),
            }
            for trial in recent
        ]
        return context.with_extension("optuna_history", {"trials": records, "scope": "whole configurations"})


class ProgramDescriptionMiddleware:
    """Disclose registered descriptions and factory docstrings on explicit opt-in."""

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        descriptions = {
            spec.id: {"description": spec.description, "docstring": inspect.getdoc(spec.factory) or ""}
            for spec in environment.decision.candidates
        }
        return context.with_extension("program_descriptions", descriptions)


class SourceCodeMiddleware:
    """Opt in to factory source disclosure, bounded per candidate.

    Factory source may not contain the complete implementation. Source is
    application data sent to the configured decision provider; it is never
    enabled by default.
    """

    def __init__(self, max_chars: int = 4000):
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer.")
        self.max_chars = max_chars

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        sources = {}
        for spec in environment.decision.candidates:
            try:
                source = inspect.getsource(spec.factory)
                sources[spec.id] = {"source": source[: self.max_chars], "truncated": len(source) > self.max_chars}
            except (OSError, TypeError):
                sources[spec.id] = {"source": None, "unavailable": True}
        return context.with_extension(
            "factory_source", {"notice": "Factory source may omit implementation code.", "candidates": sources}
        )


def make_context(spec: DecisionSpec, trial: optuna.trial.FrozenTrial, objective: str) -> DecisionContext:
    """Project nominal DSPy metadata without factories or inactive modules."""
    fields = tuple(
        (name, str(info.annotation), str(info.json_schema_extra.get("__dspy_field_type", "")))
        for name, info in spec.signature.fields.items()
    )
    return DecisionContext(
        parameter_id=spec.parameter_id,
        module_path=spec.path,
        signature_name=f"{spec.signature.__module__}.{spec.signature.__qualname__}",
        instructions=spec.signature.instructions,
        fields=fields,
        candidate_ids=tuple(component.id for component in spec.candidates),
        selections=tuple(trial.params.items()),
        visible_structure=json.dumps(copy.deepcopy(spec.visible_structure), allow_nan=False),
        objective_description=objective,
    )
