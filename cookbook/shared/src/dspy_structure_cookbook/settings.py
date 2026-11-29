"""Explicit Pydantic CLI settings and native OpenAI-compatible DSPy LMs.

CLI > constructor arguments > opted-in environment > selected dotenv > defaults.
Inspection never loads external configuration. There is no implicit dotenv search.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import urlsplit

import dspy
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, DotEnvSettingsSource, EnvSettingsSource, SettingsConfigDict

from dspy_structure_cookbook.reporting import EnvironmentMetadata, Generation


class LMSettings(BaseModel):
    """One explicit API endpoint and its fixed generation configuration."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, validate_default=True)

    model: str = "qwen2.5:3b"
    base_url: str = "http://localhost:11434/v1"
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    api_key_env: str | None = None
    temperature: float | None = Field(default=0, ge=0, allow_inf_nan=False)
    max_tokens: int = Field(default=256, gt=0)
    seed: int | None = 7
    timeout: float = Field(default=120, gt=0, allow_inf_nan=False)
    num_retries: int = Field(default=0, ge=0)
    cache: bool = True

    @field_validator("model", "api_key_env")
    @classmethod
    def nonempty(cls, value):
        if value is not None and (not value.strip() or value != value.strip()):
            raise ValueError("Use a nonempty identifier without surrounding whitespace")
        return value

    @field_validator("api_key")
    @classmethod
    def nonempty_key(cls, value):
        if value is not None and not value.get_secret_value().strip():
            raise ValueError("Credential must be nonempty")
        return value

    @field_validator("base_url")
    @classmethod
    def endpoint(cls, value):
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use an HTTP(S) API base URL without credentials, query or fragment")
        return value.rstrip("/")

    def public_metadata(self) -> EnvironmentMetadata:
        """Describe configuration without credentials or claiming pinned weights."""
        generation: Generation = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
            "cache": self.cache,
            "engine": "lm15",
            "model_type": "chat",
            "adapter": "JSONAdapter",
        }
        public = {"endpoint": self.base_url, "generation": generation, "model_id": self.model}
        digest = hashlib.sha256(json.dumps(public, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {
            "model": {"id": self.model, "digest": digest},
            "endpoint": self.base_url,
            "generation": generation,
            "identity_note": "Configuration fingerprint; endpoint model weights are unverified",
        }


class _ExplicitEnvironment(EnvSettingsSource):
    """Gate Pydantic's native source on explicit execution and environment opt-in."""

    def __call__(self):
        if (
            self.current_state.get("run") is True
            and not self.current_state.get("list")
            and self.current_state.get("use_env") is True
        ):
            return super().__call__()
        return {}


class _ExplicitDotenv(EnvSettingsSource):
    """Create the native dotenv source only after an explicit live request."""

    def __call__(self):
        path = self.current_state.get("env_file")
        if self.current_state.get("run") is True and not self.current_state.get("list") and path is not None:
            selected = Path(path)
            if not selected.is_file():
                raise ValueError("The explicitly selected env_file does not exist")
            # Disable interpolation: neither hidden environment lookups nor secret
            # expansion should happen while reading this selected file.
            source = DotEnvSettingsSource(self.settings_cls, env_file=None, dotenv_filtering="only_existing")
            source.env_vars = {
                key.casefold(): value for key, value in dotenv_values(selected, interpolate=False).items()
            }
            return source()
        return {}


class RecipeSettings(BaseSettings):
    """Reusable validated execution bounds; recipes own their concrete defaults."""

    model_config = SettingsConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        env_prefix="DSPY_COOKBOOK_",
        env_nested_delimiter="__",
        env_file=None,
        cli_kebab_case=True,
        cli_implicit_flags=True,
        nested_model_default_partial_update=True,
    )

    run: bool = False
    list: bool = False
    use_env: bool = False
    env_file: Path | None = None
    task: LMSettings = Field(default=LMSettings())
    selection_size: int = Field(default=12, gt=0)
    test_size: int = Field(default=24, gt=0)
    trials: int = Field(default=8, ge=3)
    seed: int = 7
    sampler: Literal["random", "tpe"] = "tpe"
    call_penalty: float = Field(default=0, ge=0, allow_inf_nan=False)
    output: Path = Path("evidence/cookbook-runs")
    overwrite: bool = False
    cache_dir: Path | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        return init_settings, _ExplicitEnvironment(settings_cls), _ExplicitDotenv(settings_cls)


SettingsT = TypeVar("SettingsT", bound=RecipeSettings)


def resolve_credentials(settings: SettingsT) -> SettingsT:
    """Resolve named task/decision secrets from explicitly enabled sources only."""
    if not settings.run or settings.list:
        return settings
    values = dotenv_values(settings.env_file, interpolate=False) if settings.env_file else {}
    updates = {}
    for name in ("task", "decision"):
        lm = getattr(settings, name, None)
        if lm is None or lm.api_key is not None or lm.api_key_env is None:
            continue
        key = (os.environ.get(lm.api_key_env) if settings.use_env else None) or values.get(lm.api_key_env)
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Missing explicitly selected {name} credential; enable its environment or dotenv source")
        updates[name] = lm.model_copy(update={"api_key": SecretStr(key)})
    return settings.model_copy(update=updates)


def build_lm(settings: LMSettings, *, callbacks=()) -> dspy.LM:
    """Construct native DSPy LM15 chat transport without provider discovery.

    Model is the raw endpoint API identifier. DSPy's leading openai/ selects the
    compatible protocol. An explicit placeholder prevents ambient-key fallback
    for anonymous local endpoints; authenticated endpoints require a selected key.
    """
    kwargs = settings.model_dump(exclude={"model", "base_url", "api_key_env", "api_key"})
    if kwargs["seed"] is None:
        kwargs.pop("seed")
    return dspy.LM(
        "openai/" + settings.model,
        model_type="chat",
        engine="lm15",
        api_base=settings.base_url,
        api_key=settings.api_key.get_secret_value() if settings.api_key else "cookbook-no-key",
        callbacks=list(callbacks),
        **kwargs,
    )
