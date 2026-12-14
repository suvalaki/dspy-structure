"""Explicit settings for the sequential categorical-sampler comparison.

Inspection uses constructor/CLI values and defaults only. Environment and one
selected dotenv source are available only for an explicit execution request.
The sample sizes are provisional experiment settings, not power calculations.
"""

from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dspy_structure_cookbook.settings import DecisionLMSettings, LMSettings, RecipeSettings

Seed = Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]
Seeds = Annotated[list[Seed], Field(min_length=1)]


class MLflowSettings(BaseModel):
    """Optional logging destination; construction and inspection perform no I/O.

    A missing tracking URI lets the runner choose a local SQLite store under
    its reserved output directory. Authentication must not be embedded in a URI
    that appears in public settings and plans.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, validate_default=True)

    enabled: bool = False
    tracking_uri: str | None = None
    experiment_name: str = "AG News sampler comparison"
    log_traces: bool = True
    log_traces_from_eval: bool = True

    @field_validator("experiment_name")
    @classmethod
    def explicit_experiment(cls, value):
        if not value.strip() or value != value.strip():
            raise ValueError("Use a nonempty experiment name without surrounding whitespace")
        return value

    @field_validator("tracking_uri")
    @classmethod
    def credential_free_uri(cls, value):
        if value is None:
            return value
        parsed = urlsplit(value)
        if (
            value != value.strip()
            or parsed.query
            or parsed.fragment
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError("Use a tracking URI without credentials, query or fragment")
        if parsed.scheme in ("http", "https") and parsed.hostname:
            return value.rstrip("/")
        if parsed.scheme == "sqlite" and not parsed.netloc and parsed.path:
            return value
        raise ValueError("Use an HTTP(S) or SQLite tracking URI")


class EvidenceSettings(BaseModel):
    """Explicit optional selection evidence; heldout examples are never accepted.

    Examples and mistake references disclose selection labels only when requested.
    Code reads explicitly registered class definitions without constructing
    modules or inferring arguments. Inspection never extracts source or loads examples.
    """

    model_config = ConfigDict(extra="forbid", validate_default=True)

    examples: int = Field(default=0, strict=True, ge=0, le=4)
    observations: bool = False
    error_examples: int = Field(default=0, strict=True, ge=0, le=4)
    code: bool = False
    code_chars: int = Field(default=6000, strict=True, gt=0, le=20000)


class ComparisonSettings(BaseSettings):
    """Configure independent task/decision endpoints and one sequential campaign.

    Evaluation uses one thread and native trials execute sequentially. Caching
    uses each LM's native cache setting. The caller owns DSPy's global cache
    configuration; trials still build/evaluate their selected program normally.
    Defaults are safe to inspect; execution requires real model IDs. Omit the
    target to use the full trial budget, or supply percentage points (85 rather
    than 0.85) to stop early at the first qualifying completed trial.
    All policies choose complete architecture IDs. Decision middleware excludes
    completed IDs; native Random/TPE may repeat. History defaults to all scores.
    """

    model_config = SettingsConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        env_prefix="DSPY_SAMPLER_COMPARISON_",
        env_nested_delimiter="__",
        env_file=None,
        cli_kebab_case=True,
        cli_implicit_flags=True,
        nested_model_default_partial_update=True,
        validate_default=True,
    )

    run: bool = False
    list: bool = False
    use_env: bool = False
    env_file: Path | None = None
    task: LMSettings = Field(default=LMSettings(model="task-model", base_url="http://127.0.0.1:8000/v1"))
    decision: DecisionLMSettings = Field(
        default=DecisionLMSettings(model="decision-model", base_url="http://127.0.0.1:8001", cache=False)
    )
    target_percent: float | None = Field(default=None, gt=1, le=100, allow_inf_nan=False)
    trials: int = Field(default=39, gt=0)
    seeds: Seeds = Field(default_factory=lambda: list(range(10)))
    data_seed: Seed = Field(
        default=7, description="Base offset added to each sampler seed modulo2**32 for data splitting"
    )
    order_seed: Seed = 17
    selection_size: int = Field(default=100, gt=0, description="Provisional selection partition size")
    test_size: int = Field(default=200, gt=0, description="Provisional held-out partition size")
    tpe_startup_trials: int = Field(default=10, ge=0)
    history: int | None = Field(
        default=None, ge=0, description="All completed trials by default; zero disables history"
    )
    evidence: EvidenceSettings = Field(default_factory=EvidenceSettings)
    failure_policy: Literal["stop_run", "continue_provider"] = "stop_run"
    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
    output: Path = Path("evidence/sampler-comparison-runs")
    overwrite: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        """Reuse the cookbook's explicit execution/source gates, without its fields."""
        return RecipeSettings.settings_customise_sources(
            settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
        )

    @field_validator("seeds")
    @classmethod
    def unique_seeds(cls, seeds):
        """Each seed contributes one independent block to the campaign denominator."""
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be unique")
        return seeds

    @model_validator(mode="after")
    def explicit_comparison_conditions(self):
        """Reject incomplete execution requests before constructing any clients."""
        if self.run and not self.list:
            if self.task.model in {"task-model", "decision-model"} or self.decision.model in {
                "task-model",
                "decision-model",
            }:
                raise ValueError("run requires explicit non-placeholder task and decision model IDs")
        return self

    def public_settings(self) -> dict[str, Any]:
        """Return JSON-compatible settings without secret values or secret lookup names."""
        return self.model_dump(
            mode="json", exclude={"task": {"api_key", "api_key_env"}, "decision": {"api_key", "api_key_env"}}
        )

    def cli_cmd(self):
        """Dispatch through the recipe only after native CliApp validation."""
        from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
        from dspy_structure_cookbook_sampler_comparison.run import execute

        execute(self, callbacks=(StudyArtifactsCallback(),))
