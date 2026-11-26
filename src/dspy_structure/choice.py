"""Native DSPy placeholders containing contracts, never instantiated alternatives."""

from collections.abc import Sequence

import dspy

from dspy_structure.registry import validate_signature


class UnresolvedModuleChoiceError(RuntimeError):
    """An unresolved compile-time choice was executed."""


class ModuleChoice(dspy.Module):
    """Declare an explicit lower-level occurrence with selection controls.

    Ordinary native modules can use automatic contract discovery without this
    placeholder. Use ModuleChoice when an occurrence needs candidate restrictions
    or a shared selection key, including when automatic discovery is disabled.
    It contains no instantiated alternatives, registry, selector or decision LM.

    Args:
        signature: Exact nominal DSPy signature class implemented externally.
        candidates: Optional nonempty sequence of unique registered IDs. None
            allows the full matching portfolio. Compilation checks nominal
            compatibility and canonicalizes the subset to registration order.
        shared_key: Optional nonempty study-wide key. Equal keys select the same
            candidate ID but create separate instances; default None means an
            independent decision. Shared portfolios/contracts must agree.

    Attributes:
        signature: Required exact nominal contract.
        candidates: Immutable tuple of restrictions, or None for all candidates.
        shared_key: Explicit selection-sharing key, or None.

    Raises:
        TypeError: The signature is not a supported DSPy signature class.
        ValueError: Candidate IDs are empty/duplicated/invalid, or the sharing
            key is empty or not a string.
    """

    def __init__(
        self,
        signature: type[dspy.Signature],
        *,
        candidates: Sequence[str] | None = None,
        shared_key: str | None = None,
    ) -> None:
        """Initialize this placeholder without constructing any implementation."""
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
        """Reject execution until structural compilation replaces this object.

        Args:
            **kwargs: Application inputs; they are not evaluated or inspected.

        Raises:
            UnresolvedModuleChoiceError: Always. A resolved program executes the
                selected native module directly, without a placeholder wrapper.
        """
        raise UnresolvedModuleChoiceError("Compile ModuleChoice before execution")
