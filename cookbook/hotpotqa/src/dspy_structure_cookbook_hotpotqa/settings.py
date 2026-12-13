"""Explicit application settings; construction and inspection never authorize inference."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dspy_structure_cookbook.settings import DecisionLMSettings, LMSettings


def _integer_value(value):
    if isinstance(value, bool):
        raise ValueError("Use a valid integer, not a Boolean")
    return value


Seed = Annotated[int, BeforeValidator(_integer_value), Field(ge=0, le=2**32 - 1)]


class TaskLMSettings(LMSettings):
    """Explicit native chat dialect; Ollama expects max_tokens on its wire."""

    provider: Literal["openai", "ollama"] = "openai"


class EnsembleSettings(BaseModel):
    """Explicit presentation/pooling settings for one logical decision.

    Permutation randomness is separate from the sampler's seeded weighted draw.
    Members reuse the same prepared context and native decision model.
    """

    model_config = ConfigDict(extra="forbid", validate_default=True)

    n: int = Field(default=8, gt=0)
    permutation: Literal["random", "balanced"] = "random"
    aggregation: Literal["mean_probability", "mean_log_probability"] = "mean_probability"
    permutation_seed: Seed = 7

    @field_validator("n", mode="before")
    @classmethod
    def positive_member_count(cls, value):
        """Parse explicit CLI numbers without treating Boolean flags as counts."""
        return _integer_value(value)


class HotpotSettings(BaseSettings):
    """One paired campaign over prewritten programs, with optional native MLflow."""

    model_config = SettingsConfigDict(
        extra="forbid",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        nested_model_default_partial_update=True,
        hide_input_in_errors=True,
    )

    run: bool = False
    data_file: Path = Path("hotpot_dev_distractor_v1.json")
    output: Path = Path("evidence/hotpotqa")
    cache_dir: Path = Path("build/hotpotqa-cache")
    task: TaskLMSettings = Field(default_factory=lambda: TaskLMSettings(max_tokens=1024))
    decision: DecisionLMSettings = Field(default_factory=DecisionLMSettings)
    ensemble: EnsembleSettings = Field(default_factory=EnsembleSettings)
    seeds: list[Seed] = Field(default_factory=lambda: [7], min_length=1)
    data_seed: Seed = 0
    order_seed: Seed = 17
    selection_size: int = Field(default=4, gt=0)
    test_size: int = Field(default=4, gt=0)
    trials: int = Field(default=3, gt=0)
    tpe_startup_trials: int = Field(default=1, ge=0)
    mlflow_uri: str | None = None
    experiment_name: str = "HotpotQA ensemble sampler comparison v4"
    decision_traces: bool = True

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        """Only explicit constructor/CLI settings; no ambient run flag or credentials."""
        return (init_settings,)

    @field_validator(
        "selection_size", "test_size", "trials", "tpe_startup_trials", "data_seed", "order_seed", mode="before"
    )
    @classmethod
    def integer_bounds(cls, value):
        """Let Pydantic parse CLI numbers, but never interpret a Boolean as one."""
        return _integer_value(value)

    @model_validator(mode="after")
    def unique_seeds(self):
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        if self.run and self.decision.model == "decision-model":
            raise ValueError("run requires an explicit native decision model")
        # Public plans/logging must never contain embedded credentials.
        if self.mlflow_uri is not None:
            from urllib.parse import urlsplit

            uri = urlsplit(self.mlflow_uri)
            if uri.username or uri.password or uri.query or uri.fragment:
                raise ValueError("MLflow URI must not embed credentials, query or fragment")
            if uri.scheme not in {"http", "https", "sqlite"}:
                raise ValueError("Use an HTTP(S) or SQLite MLflow URI")
        return self

    def public_settings(self):
        """No secret values or environment credential lookup names in reports."""
        return self.model_dump(
            mode="json", exclude={"task": {"api_key", "api_key_env"}, "decision": {"api_key", "api_key_env"}}
        )
