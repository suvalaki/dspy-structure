"""JSON report schema for cookbook experiments (schema 1).

Historical reports have no report_schema field. Their measurement keys retain
their meanings; current reports add explicit phases and failures. TypedDicts are
consumer contracts, not a second runtime configuration system.
"""

from typing import Literal, NotRequired, TypedDict

JSONValue = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
Phase = Literal["configure", "selection", "finalize", "assessment", "replay", "complete"]


class RowProvenance(TypedDict):
    row_index: int
    example_id: str
    input_sha256: str
    content_sha256: str


class PartitionProvenance(TypedDict):
    source_split: str
    row_indices: list[int]
    example_ids: list[str]
    rows: list[RowProvenance]
    sha256: str


class DataProvenance(TypedDict):
    task: str
    dataset: str
    revision: str
    configuration: str | None
    license: str
    dataset_card: str
    seed: int
    deduplication: str
    selection: PartitionProvenance
    test: PartitionProvenance


class Usage(TypedDict):
    logical_lm_calls: int
    failed_logical_lm_calls: int
    successful_calls_with_usage: int
    cache_or_unreported_usage_calls: int
    prompt_tokens_reported: int
    completion_tokens_reported: int


class PredictionRecord(TypedDict):
    example_id: str
    prediction: str | None
    score: float
    error: NotRequired[str]
    exact_match: NotRequired[float]
    additional_metrics: NotRequired[dict[str, float]]


class Assessment(Usage):
    quality_percent: float
    elapsed_seconds: float
    metric_calls: int
    mean_logical_lm_calls: float
    prediction_failures: int
    rows: list[PredictionRecord]
    exact_match_percent: NotRequired[float]
    additional_metric_percents: NotRequired[dict[str, float]]


class DecisionEvidence(TypedDict):
    selected: str
    probabilities: dict[str, float]
    raw_probabilities: NotRequired[dict[str, float]]
    confidence: NotRequired[float | None]
    reasoning: NotRequired[str | None]


class TrialRecord(TypedDict):
    number: int
    state: str
    params: dict[str, str]
    objective: float | None
    metric_calls: int | None
    observations: Assessment | dict[str, JSONValue]
    semantic_decisions: NotRequired[dict[str, DecisionEvidence]]


class Conditions(TypedDict):
    seed: int
    trials: int
    selection_size: int
    heldout_size: int
    sampler: str
    tpe_startup_trials: int | None
    call_penalty: float
    objective: str
    enqueued_references: list[str]
    heldout_policy: str
    cache_policy: str
    usage_note: str


class ModelIdentity(TypedDict, total=False):
    id: str
    name: str
    digest: str
    size: int
    details: dict[str, JSONValue]


class Generation(TypedDict, total=False):
    temperature: float | None
    seed: int | None
    max_tokens: int
    timeout: float
    num_retries: int
    cache: bool
    engine: str
    model_type: str
    adapter: str
    protocol: str


class EnvironmentMetadata(TypedDict, total=False):
    model: ModelIdentity
    endpoint: str
    generation: Generation
    identity_note: str
    python: str
    dspy: str
    optuna: str
    origin: str
    server_version: str
    huggingface_repository: str
    huggingface_revision: str
    huggingface_model_sha256: str


class SelectorUsage(TypedDict):
    logical_lm_calls: int
    failed_logical_lm_calls: int
    prompt_tokens_reported: int
    completion_tokens_reported: int
    decision_invocations: int
    model: str | None
    cache: bool
    estimated_cost_usd: float | None
    cost_note: str
    successful_calls_with_usage: NotRequired[int]
    cache_or_unreported_usage_calls: NotRequired[int]


class ContextRecord(TypedDict):
    trial: int
    context: dict[str, JSONValue]


class ReportBase(TypedDict):
    report_schema: Literal[1]
    recipe: str
    title: str
    metric: str
    dataset: DataProvenance | None
    environment: EnvironmentMetadata
    conditions: Conditions
    topology: dict[str, str]
    reference_params: dict[str, dict[str, str]]
    trials: list[TrialRecord]
    selector: NotRequired[SelectorUsage]
    context_records: NotRequired[list[ContextRecord]]
    context_ablation: NotRequired[str]


class ProgressFields(TypedDict, total=False):
    selection_seconds: float
    selection_metric_calls: int
    metric_call_limit: int
    best_params: dict[str, str]
    best_selection_objective: float
    heldout_references: dict[str, Assessment]
    heldout_selected: Assessment
    replay_materialized_without_calls: bool
    replay_topology_matches: bool
    replay_verified: bool
    heldout_metric_calls: int
    heldout_delta_vs_direct: float
    decision_calls_selection: int
    decision_calls_after_assessment: int


class InProgressReport(ReportBase, ProgressFields):
    status: Literal["configured", "selection_in_progress", "finalized", "heldout_in_progress"]


class FailureReport(ReportBase, ProgressFields):
    status: Literal["failed"]
    failed_phase: Phase
    error_type: str


class CompleteReport(ReportBase):
    status: Literal["complete"]
    selection_seconds: float
    selection_metric_calls: int
    metric_call_limit: int
    best_params: dict[str, str]
    best_selection_objective: float
    heldout_references: dict[str, Assessment]
    heldout_selected: Assessment
    replay_materialized_without_calls: bool
    replay_topology_matches: bool
    replay_verified: bool
    heldout_metric_calls: int
    heldout_delta_vs_direct: float
    decision_calls_selection: NotRequired[int]
    decision_calls_after_assessment: NotRequired[int]


ExperimentReport = InProgressReport | FailureReport | CompleteReport


class ReportDraft(ReportBase, ProgressFields):
    """Internal builder; public results narrow status and required fields above."""

    status: Literal["configured", "selection_in_progress", "finalized", "heldout_in_progress", "complete", "failed"]
    failed_phase: NotRequired[Phase]
    error_type: NotRequired[str]
