"""Application policy strategies supply native samplers, never a search loop."""

from dataclasses import dataclass
from typing import Literal, Protocol

import optuna


class SelectionStrategy(Protocol):
    """Choose a native Optuna sampler for a fixed structural experiment."""

    @property
    def name(self) -> str: ...

    @property
    def startup_trials(self) -> int | None: ...

    def create_sampler(self, seed: int) -> optuna.samplers.BaseSampler:
        """Return the sampler that the native study will actually use."""
        ...


@dataclass(frozen=True)
class NativeStrategy:
    """Native Random or TPE with the historical two-trial startup setting."""

    name: Literal["random", "tpe"] = "tpe"

    def __post_init__(self):
        if self.name not in ("random", "tpe"):
            raise ValueError("Native strategy must be random or tpe")

    @property
    def startup_trials(self) -> int | None:
        return 2 if self.name == "tpe" else None

    def create_sampler(self, seed: int) -> optuna.samplers.BaseSampler:
        if self.name == "random":
            return optuna.samplers.RandomSampler(seed=seed)
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=2)


@dataclass(frozen=True)
class SamplerStrategy:
    """Supply an application-configured native sampler, including DecisionSampler.

    The sampler is borrowed for one run. Its context callback and LM remain owned by
    the application. Construct a fresh strategy/sampler for independent runs.
    """

    name: str
    sampler: optuna.samplers.BaseSampler
    startup_trials: int | None = None

    def create_sampler(self, seed: int) -> optuna.samplers.BaseSampler:
        return self.sampler
