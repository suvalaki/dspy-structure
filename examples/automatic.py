"""Discover nested choices in ordinary DSPy programs using signature types.

Run ``uv run python -m examples.automatic``. The selected implementations are
deterministic; the ordinary native predictors are replaced before evaluation.
"""

import json

import dspy
import optuna

from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule
from examples.conditional import Adjust, Double, Offset, Transform


class Staged(TypedModule[Transform]):
    """A registered implementation with an ordinary native child predictor."""

    def __init__(self):
        super().__init__()
        self.adjuster = dspy.Predict(Adjust)

    def forward(self, x):
        return self.adjuster(x=2 * x)


class Program(TypedModule[Transform]):
    """The original application has no ModuleChoice placeholders."""

    def __init__(self):
        super().__init__()
        self.operation = dspy.Predict(Transform)

    def forward(self, x):
        return self.operation(x=x)


def run() -> dict:
    """Compile an ordinary hierarchical student without task or decision calls."""
    registry = ComponentRegistry()
    registry.register(Transform, Double, id="double")
    registry.register(Transform, Staged, id="staged")
    registry.register(Adjust, lambda: Offset(0), id="zero")
    registry.register(Adjust, lambda: Offset(1), id="plus_one")
    data = [dspy.Example(x=x, y=2 * x + 1).with_inputs("x") for x in range(3)]
    optimizer = StructuralOptimizer(
        registry=registry,
        metric=lambda example, prediction: float(example.y == prediction.y),
        sampler=optuna.samplers.TPESampler(seed=0),
        max_full_evals=20,
        track_stats=True,
    )
    compiled = optimizer.compile(Program(), trainset=data)
    return {"params": optimizer.study.best_params, "score": optimizer.study.best_value, "output": compiled(x=10).y}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
