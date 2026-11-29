"""Explicit settings for the BoolQ policy comparison library and native CLI."""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import CliSuppress

from dspy_structure_cookbook.settings import LMSettings, RecipeSettings
from dspy_structure_cookbook_decision.provider import DECISION_MODEL, OPENROUTER_BASE, TASK_MODEL

Policy = Literal["random", "tpe", "decision", "decision-no-history"]
POLICIES: tuple[Policy, ...] = ("random", "tpe", "decision", "decision-no-history")


class DecisionSettings(RecipeSettings):
    """Compare native samplers with independent OpenAI-compatible task/decision LMs.

    Defaults retain the historical sample sizes, trial budget and model slugs.
    The generic endpoint route does not assert weight identity. Explicit pinned
    Ollama verification is available for the historical Hugging Face GGUF recipe.
    """

    task: LMSettings = Field(
        default=LMSettings(
            model=TASK_MODEL,
            base_url="http://127.0.0.1:11435/v1",
        )
    )
    decision: LMSettings = Field(
        default=LMSettings(
            model=DECISION_MODEL,
            base_url=OPENROUTER_BASE,
            api_key_env="OPENAI_API_KEY",
            max_tokens=384,
            timeout=90,
            seed=None,
            cache=False,
        )
    )
    selection_size: int = Field(default=8, gt=0)
    test_size: int = Field(default=16, gt=0)
    trials: int = Field(default=8, ge=4)
    policies: list[Policy] = Field(default_factory=lambda: list(POLICIES), min_length=1)
    sampler: CliSuppress[Literal["random", "tpe"]] = Field(default="tpe", exclude=True)
    output: Path = Path("evidence/cookbook-decision-runs")
    verify_pinned_ollama: bool = False
    openrouter_catalog: bool = False

    @field_validator("policies")
    @classmethod
    def unique_policies(cls, policies):
        if len(set(policies)) != len(policies):
            raise ValueError("select each policy at most once")
        return policies

    @model_validator(mode="after")
    def provider_checks_are_explicit(self):
        if self.verify_pinned_ollama and self.task.model != TASK_MODEL:
            raise ValueError("pinned Ollama verification requires the exact historical task model slug")
        if self.openrouter_catalog and self.decision.base_url.rstrip("/") != OPENROUTER_BASE:
            raise ValueError("OpenRouter catalog lookup requires the OpenRouter decision endpoint")
        return self

    def cli_cmd(self):
        """Execute this explicit settings object through the recipe library."""
        from dspy_structure_cookbook_decision.run import execute

        execute(self)
