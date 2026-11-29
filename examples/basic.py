"""First lesson: select a pre-existing strategy with an ordinary Optuna objective.

Run ``python -m examples.basic --budget 4``. Everything here is deterministic
Python; no model, provider, environment file or dataset download is used.
"""

import argparse
import json

import dspy
import optuna

from dspy_structure import Registry, TypedModule


class Transform(dspy.Signature):
    """Transform an integer into the required output."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Identity(TypedModule[Transform]):
    """Keep the integer."""

    def forward(self, x):
        return dspy.Prediction(y=x)


class Double(TypedModule[Transform]):
    """Double the integer."""

    def forward(self, x):
        return dspy.Prediction(y=2 * x)


def make_registry() -> Registry:
    """Declare implementation identities, then attach explicit leaf adapters."""
    registry = Registry()
    registry.register(Transform, Identity, id="identity", description="Return x.")
    registry.register(Transform, Double, id="double", description="Return 2*x.")

    @registry.adapter("identity")
    def identity(build):
        return Identity()

    @registry.adapter(Double)
    def double(build):
        return Double()

    return registry


def dataset() -> list[dspy.Example]:
    """Create a tiny validation set rather than loading external data."""
    return [dspy.Example(x=x, y=2 * x).with_inputs("x") for x in range(1, 4)]


def metric(example, prediction, trace=None) -> float:
    """Return a per-example score; native Evaluate produces a percentage."""
    return float(example.y == prediction.y)


def run_example(*, budget: int = 4, seed: int = 0) -> dict:
    """Run native trials and deliberately keep the actual evaluated winner."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    registry = make_registry()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed))
    evaluator = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)
    best_program, best_score = None, float("-inf")

    def objective(trial):
        nonlocal best_program, best_score
        program = registry.build(Transform, trial)
        score = evaluator(program).score
        if score > best_score:
            best_program, best_score = program, score
        return score

    study.optimize(objective, n_trials=budget)
    replayed = registry.build(Transform, optuna.trial.FixedTrial(study.best_params))
    return {
        "best_score": study.best_value,
        "params": study.best_params,
        "trials": len(study.trials),
        "output": best_program(x=5).y,
        "replayed_output": replayed(x=5).y,
    }


def main() -> None:
    """Run this first offline lesson."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run_example(budget=args.budget, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
