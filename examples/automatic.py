"""Show flat root, child and whole-pipeline replacement using exact contracts.

Run ``uv run python -m examples.automatic``. Fixed selections first demonstrate
all three structures without scoring or sampling. A separate optimization keeps
the outer pipeline and selects between two arithmetic child implementations.
All selected implementations are deterministic Python; no LM is needed.
"""

import json

import dspy
import optuna

from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule, resolve_program
from examples.conditional import Double, Identity, Transform


class PipelineIO(Transform):
    """Reuse Transform's fields as a distinct pipeline contract."""


class Program(TypedModule[PipelineIO]):
    """A pipeline with one Transform child and a distinct outer contract."""

    def __init__(self):
        super().__init__()
        self.operation = dspy.Predict(Transform)

    def forward(self, x):
        return self.operation(x=x)


class FlatPipeline(TypedModule[PipelineIO]):
    """A flat alternative for the exact outer contract, with no child modules."""

    def forward(self, x):
        return dspy.Prediction(y=2 * x)


def describe_program(program: dspy.Module) -> dict[str, str]:
    """Display native module paths and implementation classes, without execution."""
    return {path: type(module).__name__ for path, module in program.named_sub_modules()}


def run() -> dict:
    """Materialize three boundaries, then optimize the retained pipeline's child."""
    registry = ComponentRegistry()
    registry.register(Transform, Double, id="double")
    registry.register(Transform, Identity, id="identity")

    # These calls materialize fixed selections; they do not run optimization.
    # 1. A flat student is replaced by a registered flat implementation.
    flat_student = dspy.Predict(Transform)
    flat_params = {"root": "double"}
    flat = resolve_program(flat_student, registry=registry, params=flat_params)

    # 2. Only Transform is registered, so Program's PipelineIO wrapper remains.
    student = Program()
    child_params = {"root.a:operation": "double"}
    child = resolve_program(student, registry=registry, params=child_params)

    # 3. This isolated registry contains ONLY the outer PipelineIO contract.
    # FlatPipeline implements PipelineIO exactly; Double implements Transform.
    root_registry = ComponentRegistry()
    root_registry.register(PipelineIO, FlatPipeline, id="flat-pipeline")
    root_params = {"root": "flat-pipeline"}
    root = resolve_program(student, registry=root_registry, params=root_params)

    # Neither source class is registered. Eligibility follows the occurrence's
    # exact contract, including at the root. The original is not a keep candidate;
    # register it explicitly to offer it, or use fixed() to protect an occurrence.
    # The optimizer below really samples architectures and scores them on data.
    data = [dspy.Example(x=x, y=2 * x).with_inputs("x") for x in range(3)]
    optimizer = StructuralOptimizer(
        registry=registry,
        metric=lambda example, prediction: float(example.y == prediction.y),
        sampler=optuna.samplers.RandomSampler(seed=42),
        max_full_evals=8,
        track_stats=True,
    )
    compiled = optimizer.compile(student, valset=data)
    return {
        "fixed_selection_materialization": {
            "conditions": "fixed selections; no optimization, scoring or model calls",
            "flat_root_replacement": {
                "registered_contract": "Transform",
                "params": flat_params,
                "before": describe_program(flat_student),
                "after": describe_program(flat),
                "output": flat(x=10).y,
            },
            "child_replacement": {
                "registered_contract": "Transform",
                "params": child_params,
                "before": describe_program(student),
                "after": describe_program(child),
                "output": child(x=10).y,
            },
            "whole_pipeline_replacement": {
                "registered_contract": "PipelineIO (isolated registry; no Transform alternatives)",
                "params": root_params,
                "before": describe_program(student),
                "after": describe_program(root),
                "output": root(x=10).y,
            },
        },
        "optimization": {
            "conditions": "native Random search; three selection examples; eight full evaluations",
            "params": optimizer.study.best_params,
            "score": optimizer.study.best_value,
            "winner": describe_program(compiled),
            "output": compiled(x=10).y,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
