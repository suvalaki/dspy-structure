"""Canonical contract errors and actionable legacy-API deprecation warnings."""

import sys
import warnings


class ContractError(ValueError):
    """An active module's nominal contract cannot be established safely.

    Args:
        path: Structural occurrence path identifying the unsupported module.
        reason: Concise diagnostic without source text, prompts or credentials.

    Attributes:
        path: The supplied structural occurrence path.
        reason: The supplied diagnostic reason.
    """

    def __init__(self, path: str, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(
            f"Cannot determine contract at {path}: {reason}. "
            "Declare a TypedModule[Signature] contract, use fixed(module) for a fixed scaffold, "
            "or auto_discover=False."
        )


class LegacyAPIWarning(DeprecationWarning):
    """Warn that an explicitly used compatibility route is deprecated.

    Args:
        message: Actionable deprecation and replacement guidance.
    """

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def warn_legacy(feature: str, replacement: str) -> None:
    """Emit migration guidance at the first caller outside this package.

    Args:
        feature: Name of the deprecated API or contract declaration being used.
        replacement: Canonical replacement the caller should adopt.
    """
    frame = sys._getframe(1)
    while frame.f_back is not None:
        module = frame.f_globals.get("__name__", "")
        if not module.startswith(("dspy_structure", "importlib", "_frozen_importlib", "dspy.", "optuna.")):
            break
        frame = frame.f_back
    try:
        # Explicit caller coordinates avoid double-skipping importlib frames:
        # Python's warnings stacklevel handling also skips those internally.
        warnings.warn_explicit(
            f"{feature} is deprecated and will be removed in the next breaking release. Use {replacement}.",
            LegacyAPIWarning,
            filename=frame.f_code.co_filename,
            lineno=frame.f_lineno,
            module=frame.f_globals.get("__name__", ""),
            registry=frame.f_globals.setdefault("__warningregistry__", {}),
        )
    finally:
        del frame
