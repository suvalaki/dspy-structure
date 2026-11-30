"""Explicit settings for the BoolQ policy comparison library and native CLI."""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import CliSuppress

from dspy_structure_cookbook.settings import DecisionLMSettings, LMSettings, RecipeSettings
from dspy_structure_cookbook_decision.provider import DECISION_BASE, DECISION_MODEL, TASK_MODEL

Policy = Literal["random", "tpe", "decision", "decision-no-history"]
POLICIES: tuple[Policy, ...] = ("random", "tpe", "decision", "decision-no-history")


class DecisionSettings(RecipeSettings):
    """Compare native samplers with task chat and native System One decision LMs.

    Defaults retain the historical sample sizes and trial budget.
    The generic endpoint route does not assert weight identity. Explicit pinned
    Ollama verification is available for the historical Hugging Face GGUF recipe.
    """

    task: LMSettings = Field(
        default=LMSettings(
            model=TASK_MODEL,
            base_url="http://127.0.0.1:11435/v1",
        )
    )
    decision: DecisionLMSettings = Field(
        default=DecisionLMSettings(
            model=DECISION_MODEL,
            base_url=DECISION_BASE,
            timeout=90,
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

    @field_validator("policies")
    @classmethod
    def unique_policies(cls, policies):
        if len(set(policies)) != len(policies):
            raise ValueError("select each policy at most once")
        return policies

    @model_validator(mode="after")
    def provider_checks_are_explicit(self):
        if (
            self.run
            and not self.list
            and any(policy.startswith("decision") for policy in self.policies)
            and self.decision.model == "decision-model"
        ):
            raise ValueError("run requires an explicit native decision model ID")
        if self.verify_pinned_ollama and self.task.model != TASK_MODEL:
            raise ValueError("pinned Ollama verification requires the exact historical task model slug")
        return self

    def cli_cmd(self):
        """Execute this explicit settings object through the recipe library."""
        from dspy_structure_cookbook_decision.run import execute

        execute(self)
