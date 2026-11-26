"""Stable advanced decision metadata shared by resolution and enrichment."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import dspy

from dspy_structure.registry import ComponentSpec


@dataclass(frozen=True)
class DecisionSpec:
    """One active structural decision, registered before categorical sampling.

    Records describe compile-time choices; they do not execute modules or own
    scoring/search policies. Consumers should enrich presentation without
    changing candidates, invoking factories, or mutating signature classes.

    Attributes:
        parameter_id: Stable branch-qualified native Optuna parameter name.
        path: Canonical occurrence path of this active choice.
        signature: Exact nominal native DSPy signature class.
        candidates: Eligible immutable component records in categorical order.
        shared_key: Explicit shared-selection key, or None for independent choices.
        visible_structure: JSON-compatible snapshot of the active partial program,
            prior selections and occurrence-to-parameter identities.
    """

    parameter_id: str
    path: str
    signature: type[dspy.Signature]
    candidates: tuple[ComponentSpec, ...]
    shared_key: str | None
    visible_structure: Mapping[str, Any]
