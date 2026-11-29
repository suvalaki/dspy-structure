"""CSV comparison contract for the decision-sampler recipe."""

from typing import TypedDict

from dspy_structure_cookbook.reporting import EnvironmentMetadata, JSONValue


class CatalogPricing(TypedDict, total=False):
    """Known per-token prices; absent values remain unknown."""

    prompt: float | str
    completion: float | str


class ModelCatalog(TypedDict):
    """Explicitly requested OpenRouter model metadata used for cost estimates."""

    id: str
    pricing: CatalogPricing | None
    context_length: int | None
    supported_parameters: list[str] | None


class DecisionEnvironmentReport(TypedDict):
    """Credential-free settings, model configuration and source provenance."""

    recorded_at_utc: str
    task: EnvironmentMetadata
    decision: EnvironmentMetadata | None
    decision_model_catalog: ModelCatalog | None
    settings: dict[str, JSONValue]
    versions: dict[str, str]
    source_sha256_lf: dict[str, str]
    dependency_source_sha256_lf: dict[str, str]


ComparisonRow = TypedDict(
    "ComparisonRow",
    {
        "Policy": str,
        "Direct %": float,
        "Selected %": float,
        "Delta points": float,
        "Root": str,
        "Task calls/example": float,
        "Decision invocations": int,
        "Decision LM starts": int,
        "Decision prompt tokens": int,
        "Decision completion tokens": int,
        "Estimated selector USD": float | None,
    },
)
