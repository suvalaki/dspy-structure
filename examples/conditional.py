"""Optimize a tiny native DSPy program with conditional and shared choices.

Run from the repository root: ``uv run python -m examples.conditional``.
All task implementations are deterministic Python DSPy modules. The optional
semantic-mock mode supplies explicitly synthetic uniform provider evidence.
"""

import argparse
import json
from contextlib import nullcontext

import dspy
import optuna

from dspy_structure import ComponentRegistry, DecisionSampler, ModuleChoice, StructuralOptimizer, TypedModule
from examples.offline_provider import offline_decision_lm


class Transform(dspy.Signature):
    """Transform an integer."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Adjust(dspy.Signature):
    """Adjust an integer by a fixed offset."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class PairContract(dspy.Signature):
    """Sum two independently adjusted integer transformations."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Identity(TypedModule[Transform]):
    """Keep the supplied integer."""

    def forward(self, x):
        return dspy.Prediction(y=x)


class Double(TypedModule[Transform]):
    """Double the supplied integer."""

    def forward(self, x):
        return dspy.Prediction(y=2 * x)


class Offset(TypedModule[Adjust]):
    """Apply a configured deterministic offset."""

    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return dspy.Prediction(y=x + self.delta)


class Staged(TypedModule[Transform]):
    """Double, then resolve an additional offset implementation."""

    def __init__(self):
        super().__init__()
        self.adjuster = ModuleChoice(Adjust)

    def forward(self, x):
        return self.adjuster(x=2 * x)


class PairProgram(TypedModule[PairContract]):
    """Share the outer strategy ID while keeping two concrete instances.

    When ``staged`` is selected, the two nested offsets remain independent.
    This gives eleven conditional architectures: identity, double, and nine
    pairs of offsets in the staged branch.
    """

    def __init__(self):
        super().__init__()
        self.first = ModuleChoice(Transform, shared_key="strategy")
        self.second = ModuleChoice(Transform, shared_key="strategy")

    def forward(self, x):
        return dspy.Prediction(y=self.first(x=x).y + self.second(x=x).y)


def make_registry() -> ComponentRegistry:
    """Register fixed explicit factories without instantiating alternatives."""
    registry = ComponentRegistry()
    registry.register(Transform, Identity, id="identity", description="Keep x.")
    registry.register(Transform, Double, id="double", description="Return 2*x.")
    registry.register(Transform, Staged, id="staged", description="Double then choose a nested offset.")
    for candidate_id, delta in [("zero", 0), ("plus_one", 1), ("minus_one", -1)]:
        registry.register(Adjust, lambda delta=delta: Offset(delta), id=candidate_id, description=f"Add {delta}.")
    return registry


def dataset() -> list[dspy.Example]:
    """Return five deterministic examples; holdout testing remains external."""
    return [dspy.Example(x=x, y=4 * x + 1).with_inputs("x") for x in range(1, 6)]


def metric(example, prediction, trace=None) -> float:
    """Score whole-program absolute error, matching native DSPy metric shape."""
    return 1.0 / (1.0 + abs(example.y - prediction.y))


def run_example(
    mode: str = "tpe",
    *,
    seed: int = 0,
    budget: int = 8,
    decision_model: str = "typesafe:jev-latest",
    allow_live: bool = False,
) -> dict:
    """Compile and run an example; live provider calls require explicit opt-in."""
    if mode not in {"random", "tpe", "semantic-mock", "semantic-live"}:
        raise ValueError("Unknown example sampler.")
    if mode == "semantic-live" and not allow_live:
        raise ValueError("Live semantic calls require --allow-live and provider credentials.")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("budget must be a positive integer.")
    manager = offline_decision_lm() if mode == "semantic-mock" else nullcontext((None, []))
    with manager as (mock_lm, records):
        live_lm = dspy.LM(decision_model, engine="lm15") if mode == "semantic-live" else None
        try:
            if mode.startswith("semantic"):
                sampler = DecisionSampler(lm=mock_lm if mock_lm is not None else live_lm, seed=seed)
            elif mode == "random":
                sampler = optuna.samplers.RandomSampler(seed=seed)
            else:
                sampler = optuna.samplers.TPESampler(seed=seed)
            optimizer = StructuralOptimizer(
                registry=make_registry(), metric=metric, sampler=sampler, max_full_evals=budget, track_stats=True
            )
            compiled = optimizer.compile(PairProgram(), trainset=dataset(), valset=dataset())
            return {
                "sampler": mode,
                "evidence": "synthetic uniform HTTP provider responses"
                if mock_lm is not None
                else "native sampler/provider",
                "best_score": optimizer.study.best_value,
                "params": optimizer.study.best_params,
                "metric_calls": sum(trial.user_attrs.get("metric_calls", 0) for trial in optimizer.study.trials),
                "mock_decision_http_calls": len(records),
                "input": 10,
                "output": compiled(x=10).y,
                "shared_strategy_separate_instances": compiled.first is not compiled.second,
            }
        finally:
            if live_lm is not None:
                live_lm.close()


def main() -> None:
    """Run the explicit offline/default or opt-in live example CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=["random", "tpe", "semantic-mock", "semantic-live"], default="tpe")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=8, help="Validation-set equivalents; five metric calls each.")
    parser.add_argument("--decision-model", default="typesafe:jev-latest")
    parser.add_argument(
        "--allow-live", action="store_true", help="Explicitly authorize provider calls, which may incur cost."
    )
    args = parser.parse_args()
    if args.sampler == "semantic-live" and not args.allow_live:
        parser.error("--sampler semantic-live requires --allow-live")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    result = run_example(
        args.sampler, seed=args.seed, budget=args.budget, decision_model=args.decision_model, allow_live=args.allow_live
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
