"""Composable, bounded semantic context assembled from native study history."""

from __future__ import annotations

import copy
import inspect
import json
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Protocol

import optuna

from dspy_structure.decisions import DecisionSpec
from dspy_structure.errors import warn_legacy
from dspy_structure.registry import RegistrySnapshot


@dataclass(frozen=True)
class DecisionContext:
    """Immutable decision contract with namespaced JSON enrichment.

    Core fields contain only immutable strings and tuples. Middleware returns a
    replacement with enriched ``extensions``; the sampler verifies the core.
    ``visible_structure`` is a JSON string, avoiding live module disclosure.

    Attributes:
        parameter_id: Stable branch-qualified Optuna parameter identity.
        module_path: Current occurrence path in the visible DSPy structure.
        signature_name: Fully qualified nominal signature name for presentation.
        instructions: Native signature instructions.
        fields: Immutable triples of field name, annotation text and field role.
        candidate_ids: Ordered eligible registered implementation IDs.
        selections: Earlier selections in the same trial, as immutable pairs.
        visible_structure: JSON text describing currently visible structure.
        objective_description: Application's scalar maximization objective text.
        extensions: Namespaced JSON enrichment. Use ``with_extension`` to
            produce a new context without changing the mandatory contract.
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
        """Return a new context with copied JSON enrichment under a namespace.

        Args:
            namespace: Nonempty application or middleware namespace.
            value: JSON-compatible data; no factories or live runtime objects.

        Returns:
            A replacement context whose core contract is unchanged. The value
            is copied through a strict JSON serialization round trip.

        Raises:
            TypeError: The enrichment is not JSON serializable.
            ValueError: The namespace is empty or values include nonfinite JSON
                numbers.
        """
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("Extension namespace must be a nonempty string.")
        encoded = json.dumps(value, allow_nan=False)
        return replace(self, extensions={**self.extensions, namespace: json.loads(encoded)})

    def core(self) -> tuple[Any, ...]:
        """Deprecated internal-field projection; enrich with with_extension.

        Emits LegacyAPIWarning. Core comparison belongs to the sampler;
        application middleware should return a context using with_extension.

        Returns:
            An immutable tuple excluding optional enrichment. The sampler
            compares this contract after every middleware invocation.
        """
        warn_legacy("DecisionContext.core()", "DecisionContext.with_extension() for enrichment")
        return self._core()

    def _core(self) -> tuple[Any, ...]:
        """Return mandatory immutable fields for internal middleware validation."""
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
        """Serialize a bounded JSON projection for the configured decision LM.

        Args:
            max_chars: Maximum serialized character count, not token count.

        Returns:
            JSON containing mandatory fields and namespaced enrichment, without
            live module, registry, factory, sampler or study objects.

        Raises:
            TypeError: Directly supplied enrichment is not JSON serializable.
            ValueError: Context is invalid JSON or exceeds the character bound.
                Oversize context is rejected rather than silently truncated.
        """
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

    Args:
        study: Native Optuna study queried by history middleware.
    """

    def __init__(self, study: optuna.Study):
        self._study = study

    def get_trials(self, *, states=None) -> list[optuna.trial.FrozenTrial]:
        """Read copied native trials without exposing trial mutation methods.

        Args:
            states: Optional native trial-state filter passed to Optuna.

        Returns:
            Independent native FrozenTrials in the study's trial order.
        """
        return self._study.get_trials(deepcopy=True, states=states)

    def _recent_completed(self, max_trials: int) -> list[optuna.trial.FrozenTrial]:
        """Copy only bounded completed records needed by the built-in history.

        Native history remains the source of truth. The un-copied query is used
        only internally and never returned to custom middleware.
        """
        trials = self._study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        recent = trials[-max_trials:]
        if recent:
            best = self._study.best_trial
            if all(trial.number != best.number for trial in recent):
                recent = [best] + recent
        return copy.deepcopy(recent)

    @property
    def best_trial(self) -> optuna.trial.FrozenTrial:
        """Read the native best completed trial as an independent copy.

        Raises:
            ValueError: The native study has no completed trial.
        """
        return self._study.best_trial


@dataclass(frozen=True)
class ContextEnvironment:
    """Read-only inputs for cooperative context enrichment.

    Attributes:
        study: Query-only facade returning copied native trial records.
        trial: Independent native FrozenTrial for the current sampling hook.
        registry: Fixed registry snapshot, with application-owned factories.
        decision: Current active decision and its eligible candidate records.

    Middleware must not invoke factories, sampling, scoring or hidden model
    calls. Python object access is not a security isolation mechanism.
    """

    study: StudyHistory
    trial: optuna.trial.FrozenTrial
    registry: RegistrySnapshot
    decision: DecisionSpec


class ContextMiddleware(Protocol):
    """Protocol for pure namespaced context enrichment.

    Implement ``__call__(context, environment)`` and return a DecisionContext
    with the same mandatory core, usually via ``context.with_extension``.
    Enrichers run after default history and in their supplied order. They may
    read available evidence but may not sample, mutate trials, change candidate
    IDs or run hidden metrics/model requests. Additional measured observations
    belong to explicitly budgeted scoring strategies.
    """

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        """Enrich the context without changing its mandatory core.

        Args:
            context: Current immutable decision contract and JSON extensions.
            environment: Read-only study queries, copied native trial, registry
                snapshot and active decision metadata.

        Returns:
            A context with the same mandatory fields and additional JSON data.
        """
        ...


class OptunaHistoryMiddleware:
    """Add recent completed configurations and the best, without duplication.

    Args:
        max_trials: Positive recent-completed-trial window, default twenty. An
            older best trial is added once outside that window, so the payload
            can contain ``max_trials + 1`` records.

    Raises:
        ValueError: The window is not a positive integer.

    The ``optuna_history`` namespace includes native trial number, complete
    parameter configuration, objective value and ``scoring_observations``.
    Failed and pruned trials are omitted. Unmeasured candidates remain unknown;
    whole-program scores do not estimate individual causal contributions.

    DecisionSampler enables the default window automatically. To replace it,
    construct the sampler with ``history=False`` and explicitly supply this
    middleware with the desired window.
    """

    def __init__(self, max_trials: int = 20):
        if isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials <= 0:
            raise ValueError("max_trials must be a positive integer.")
        self.max_trials = max_trials

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        recent = environment.study._recent_completed(self.max_trials)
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


def _factory_target(factory: Any) -> Any:
    """Read a configured factory's implementation without inspecting bindings."""
    while isinstance(factory, partial):
        factory = factory.func
    return factory


class ProgramDescriptionMiddleware:
    """Opt in to registered descriptions and factory docstring disclosure.

    Adds the ``program_descriptions`` namespace for currently eligible
    candidates, without instantiating inactive factories. Missing descriptions
    and docstrings are empty strings. This middleware is not enabled by
    default: enrichment is application data sent to a live decision provider.
    Configured partial factories disclose the implementation's docstring;
    bound constructor arguments are not added to context.
    """

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        descriptions = {
            spec.id: {"description": spec.description, "docstring": inspect.getdoc(_factory_target(spec.factory)) or ""}
            for spec in environment.decision.candidates
        }
        return context.with_extension("program_descriptions", descriptions)


class SourceCodeMiddleware:
    """Opt in to factory source disclosure, bounded per candidate.

    Factory source may not contain the complete implementation. Source is
    application data sent to the configured decision provider; it is never
    enabled by default.

    Args:
        max_chars: Positive source character bound per eligible candidate;
            default four thousand. This is separate from the sampler's total
            context character bound and is not a token budget.

    Raises:
        ValueError: The per-candidate bound is not a positive integer.

    Adds ``factory_source`` with an explicit notice, source text and truncation
    flags. Uninspectable factories are marked unavailable instead of inventing
    their source. A factory may delegate to code not present in this snippet.
    Review this disclosure before using it with a live model provider.
    Configured partial factories disclose their implementation's source without
    adding bound constructor arguments. Source itself may contain sensitive data.
    """

    def __init__(self, max_chars: int = 4000):
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer.")
        self.max_chars = max_chars

    def __call__(self, context: DecisionContext, environment: ContextEnvironment) -> DecisionContext:
        sources = {}
        for spec in environment.decision.candidates:
            try:
                source = inspect.getsource(_factory_target(spec.factory))
                sources[spec.id] = {"source": source[: self.max_chars], "truncated": len(source) > self.max_chars}
            except (OSError, TypeError):
                sources[spec.id] = {"source": None, "unavailable": True}
        return context.with_extension(
            "factory_source", {"notice": "Factory source may omit implementation code.", "candidates": sources}
        )


def make_context(spec: DecisionSpec, trial: optuna.trial.FrozenTrial, objective: str) -> DecisionContext:
    """Project nominal DSPy metadata without factories or inactive modules.

    Args:
        spec: Registered metadata for the current active structural choice.
        trial: Native frozen view containing earlier choices in the same trial.
        objective: Text describing the application's maximization objective.

    Returns:
        Mandatory immutable context with an initially empty enrichment mapping.
        Subsequent middleware owns optional descriptions, source and history.
    """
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
