"""Native DSPy placeholders containing contracts, never instantiated alternatives."""

from collections.abc import Sequence

import dspy

from dspy_structure.registry import validate_signature


class UnresolvedModuleChoiceError(RuntimeError):
    """An unresolved compile-time choice was executed."""


class ModuleChoice(dspy.Module):
    """Declare a compile-time implementation choice within an ordinary DSPy module.

    Args:
        signature: Exact nominal DSPy signature class.
        candidates: Optional nonempty subset of registered IDs.
        shared_key: Optional study-wide selection key; instances remain separate.
    """

    def __init__(
        self,
        signature: type[dspy.Signature],
        *,
        candidates: Sequence[str] | None = None,
        shared_key: str | None = None,
    ) -> None:
        super().__init__()
        validate_signature(signature)
        if candidates is not None:
            if isinstance(candidates, str) or not candidates:
                raise ValueError("candidates must be a nonempty sequence of unique IDs")
            if any(not isinstance(item, str) or not item for item in candidates) or len(set(candidates)) != len(
                candidates
            ):
                raise ValueError("candidates must be a nonempty sequence of unique IDs")
            candidates = tuple(candidates)
        if shared_key is not None and (not isinstance(shared_key, str) or not shared_key):
            raise ValueError("shared_key must be a nonempty string")
        self.signature = signature
        self.candidates = candidates
        self.shared_key = shared_key

    def forward(self, **kwargs) -> dspy.Prediction:
        """Fail until a structural optimizer resolves this placeholder."""
        raise UnresolvedModuleChoiceError("Compile ModuleChoice before execution")
