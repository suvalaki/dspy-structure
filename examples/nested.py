"""Second lesson: declared child strategies and explicit adapter wiring.

The eleven behavioral alternatives match the earlier synthetic task: return
2*x, return 4*x, or combine two selected offsets after doubling. Parameter names
and the construction API changed in 0.2. Historical reports remain historical.
"""

import argparse
import json
from contextlib import nullcontext
from itertools import product

import dspy
import optuna

from dspy_structure import DecisionSampler, Registry, TypedModule
from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ExcludeEvaluated,
    ImplementationContext,
    ObjectiveContext,
    TrialHistory,
)
from examples.offline_provider import offline_decision_lm


class Task(dspy.Signature):
    """Produce the required integer transformation."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Adjust(dspy.Signature):
    """Add a fixed offset to an integer."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Identity(TypedModule[Task]):
    """Return two copies of x."""

    def forward(self, x):
        return dspy.Prediction(y=2 * x)


class Double(TypedModule[Task]):
    """Return two copies of doubled x."""

    def forward(self, x):
        return dspy.Prediction(y=4 * x)


class Offset(TypedModule[Adjust]):
    """A pre-existing strategy with a normal heterogeneous constructor."""

    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return dspy.Prediction(y=x + self.delta)


class Staged(TypedModule[Task]):
    """Receive already selected typed strategies through the constructor."""

    def __init__(self, first: TypedModule[Adjust], second: TypedModule[Adjust]):
        super().__init__()
        self.first = first
        self.second = second

    def forward(self, x):
        return dspy.Prediction(y=self.first(x=2 * x).y + self.second(x=2 * x).y)


def make_registry() -> Registry:
    """Declare children before dispatch; bind constructor values in adapters."""
    registry = Registry()
    registry.register(Task, Identity, id="identity", description="Return 2*x.")
    registry.register(Task, Double, id="double", description="Return 4*x.")
    registry.register(
        Task,
        Staged,
        id="staged",
        children={"first": Adjust, "second": Adjust},
        description="Double x twice and add independently selected offsets.",
    )

    for candidate_id, delta in [("zero", 0), ("plus_one", 1), ("minus_one", -1)]:
        registry.register(Adjust, Offset, id=candidate_id, description=f"Add the explicit base plus {delta}.")

    @registry.adapter(Identity)
    def identity(build, base=0):
        return Identity()

    @registry.adapter("double")
    def double(build, base=0):
        return Double()

    @registry.adapter(Staged)
    def staged(build, base=0):
        # Slots are declared above. Both IDs are selected before this adapter runs.
        return Staged(build.child("first", base=base), build.child("second", base=0))

    for candidate_id, delta in [("zero", 0), ("plus_one", 1), ("minus_one", -1)]:

        def offset(build, base=0, delta=delta):
            return Offset(base + delta)

        # Offset has three registered IDs, so the ID string is intentionally explicit.
        registry.adapter(candidate_id)(offset)
    return registry


def architecture_catalog() -> dict[str, dict[str, str]]:
    """Name each complete program before optimization, including nested choices.

    The execution programs remain nested. A single Optuna choice now names the
    whole selection, so completion-based exclusion does not retire a parent
    before its other child combinations have been tried.
    """
    choices = {"identity": {"root": "identity"}, "double": {"root": "double"}}
    for first, second in product(("zero", "plus_one", "minus_one"), repeat=2):
        choices[f"staged[first={first},second={second}]"] = {
            "root": "staged",
            "root::staged.a:first": first,
            "root::staged.a:second": second,
        }
    return choices


def implementation_details() -> dict[str, str]:
    """Supply authored behavior and adapter-bound values without inference."""
    return {
        "identity": "Return 2*x.",
        "double": "Return 4*x.",
        "staged": "Add two independently configured Offset children, each receiving 2*x.",
        "zero": "Offset receives the explicitly passed base plus 0.",
        "plus_one": "Offset receives the explicitly passed base plus 1.",
        "minus_one": "Offset receives the explicitly passed base minus 1.",
    }


def make_architecture_registry(component_registry: Registry | None = None) -> Registry:
    """Declare eleven complete alternatives over the same three actual classes.

    Args:
        component_registry: Explicit nested component declarations to replay.
            If omitted, create the ordinary make_registry declarations above.
    """
    components = make_registry() if component_registry is None else component_registry
    registry = Registry()
    root_classes = {"identity": Identity, "double": Double, "staged": Staged}
    for identifier, params in architecture_catalog().items():
        implementation = root_classes[params["root"]]
        # The architecture map and component definitions already explain this
        # ID. Do not add an outer description that just repeats that same map.
        registry.register(Task, implementation, id=identifier)
        # The complete component selection is already fixed by this ID.
        # FixedTrial reconstructs it; there is no second sampler or evaluation.
        registry.adapter(identifier)(
            lambda build, base=0, params=params: components.build(
                Task, optuna.trial.FixedTrial(dict(params)), base=base
            )
        )
    return registry


def dataset() -> list[dspy.Example]:
    """Create the same five integer targets for every search mechanism."""
    return [dspy.Example(x=x, y=4 * x + 1).with_inputs("x") for x in range(1, 6)]


def metric(example, prediction, trace=None) -> float:
    """Evaluate the complete selected program with a smooth error score."""
    return 1.0 / (1.0 + abs(example.y - prediction.y))


def run_example(mode: str = "tpe", *, seed: int = 0, budget: int = 8) -> dict:
    """Use the identical declarations, adapters and initialization under each native sampler."""
    if mode not in {"random", "tpe", "semantic-mock"}:
        raise ValueError("Unknown example sampler")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    manager = offline_decision_lm() if mode == "semantic-mock" else nullcontext((None, []))
    with manager as (lm, records):
        catalog = architecture_catalog()
        sampler = (
            DecisionSampler(
                lm=lm,
                seed=seed,
                middleware=(
                    ExcludeEvaluated(),
                    ArchitectureContext(catalog),
                    ContractContext(),
                    ObjectiveContext(),
                    ImplementationContext(implementation_details()),
                    TrialHistory(),
                ),
            )
            if mode == "semantic-mock"
            else optuna.samplers.RandomSampler(seed=seed)
            if mode == "random"
            else optuna.samplers.TPESampler(seed=seed)
        )
        registry = make_architecture_registry()
        study = optuna.create_study(direction="maximize", sampler=sampler)
        evaluator = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)
        best_program, best_score = None, float("-inf")

        def objective(trial):
            nonlocal best_program, best_score
            program = registry.build(Task, trial, base=0)
            score = evaluator(program).score
            if isinstance(sampler, DecisionSampler):
                trial.set_user_attr("decision_probabilities", sampler.decisions.pop(trial.number, {}))
            if score > best_score:
                best_program, best_score = program, score
            return score

        # Native baselines retain repeats. The decision-only exclusion policy
        # visits at most eleven complete architectures, without a failed extra
        # attempt when the final singleton has been evaluated.
        trial_limit = min(budget, len(catalog)) if mode == "semantic-mock" else budget
        study.optimize(objective, n_trials=trial_limit)
        replayed = registry.build(Task, optuna.trial.FixedTrial(study.best_params), base=0)
        return {
            "sampler": mode,
            "evidence": "mock uniform probabilities; no semantic quality claim" if lm else "native sampler",
            "best_score": study.best_value,
            "params": study.best_params,
            "configuration": catalog[study.best_params["root"]],
            "trials": len(study.trials),
            "unique_architectures": len({trial.params["root"] for trial in study.trials}),
            "termination": "catalog_exhausted"
            if mode == "semantic-mock" and len(study.trials) == len(catalog)
            else "attempt_limit",
            "metric_calls": len(dataset()) * len(study.trials),
            "mock_decision_http_calls": len(records),
            "input": 10,
            "output": best_program(x=10).y,
            "replayed_output": replayed(x=10).y,
        }


def main() -> None:
    """Run the explicit construction lesson with an offline sampler."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=["random", "tpe", "semantic-mock"], default="tpe")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run_example(args.sampler, seed=args.seed, budget=args.budget), indent=2))


if __name__ == "__main__":
    main()
