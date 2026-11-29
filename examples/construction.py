"""Declared strategies, exact adapter dispatch and heterogeneous construction.

Parents share one external ``base`` input. Each adapter maps it explicitly to
its selected child's own arguments. The declared slot name ``shift`` is unrelated
to the parent's ``operation`` attribute: no attribute or constructor inference runs.
"""

import json

import dspy
import optuna

from dspy_structure import Registry, TypedModule


class Task(dspy.Signature):
    """Apply a composed arithmetic strategy."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Shift(dspy.Signature):
    """Shift an integer through a pre-existing implementation."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Add(TypedModule[Shift]):
    """Existing implementation with a positional amount."""

    def __init__(self, amount):
        super().__init__()
        self.amount = amount

    def forward(self, x):
        return dspy.Prediction(y=x + self.amount)


class Subtract(TypedModule[Shift]):
    """Existing implementation with a keyword-only delta."""

    def __init__(self, *, delta):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return dspy.Prediction(y=x - self.delta)


class FancyShift(TypedModule[Shift]):
    """Existing bounded implementation requiring two different settings."""

    def __init__(self, step, limit):
        super().__init__()
        self.step = step
        self.limit = limit

    def forward(self, x):
        return dspy.Prediction(y=min(x + self.step, self.limit))


def make_fancy(step, limit):
    """An application-owned factory for a pre-existing implementation."""
    return FancyShift(step, limit)


class Before(TypedModule[Task]):
    """Shift before doubling, storing the dependency under an ordinary attribute."""

    def __init__(self, strategy: TypedModule[Shift]):
        super().__init__()
        self.operation = strategy

    def forward(self, x):
        return dspy.Prediction(y=2 * self.operation(x=x).y)


class After(TypedModule[Task]):
    """Double before shifting."""

    def __init__(self, strategy: TypedModule[Shift]):
        super().__init__()
        self.operation = strategy

    def forward(self, x):
        return self.operation(x=2 * x)


def add_id() -> str:
    """Return Add's actual default ID; explicit IDs are preferable across entrypoints."""
    return f"{Add.__module__}.{Add.__qualname__}"


def make_registry() -> Registry:
    """Separate fixed implementation declarations from construction dispatch."""
    registry = Registry()
    registry.register(Shift, Add)  # Default ID is the actual qualified Python class name.
    registry.register(Shift, Subtract, id="subtract")
    registry.register(Shift, FancyShift, id="fancy")
    registry.register(Task, Before, id="before", children={"shift": Shift})
    registry.register(Task, After, id="after", children={"shift": Shift})

    @registry.adapter(Add)
    def add(build, amount):
        return Add(amount)

    @registry.adapter("subtract")
    def subtract(build, amount):
        return Subtract(delta=-amount)

    @registry.adapter(FancyShift)
    def fancy(build, step, limit):
        return make_fancy(step, limit)

    @registry.adapter(Before)
    def before_fallback(build, base=3):
        # Omitted pattern entries fall back by declared child contract.
        return Before(build.child("shift", amount=base + 1))

    @registry.adapter("before", children={"shift": Add})
    def before_add(build, base=3):
        # Exact Add dispatch overrides the fallback and derives another amount.
        return Before(build.child("shift", amount=base * 2))

    @registry.adapter(Before, children={"shift": "fancy"})
    def before_fancy(build, base=3):
        return Before(build.child("shift", step=base + 2, limit=base * 5))

    @registry.adapter("after", children={"shift": Shift})
    def after_fallback(build, base=3):
        # Naming the exact declared Signature is equivalent to omitting that entry.
        return After(build.child("shift", amount=base + 1))

    @registry.adapter(After, children={"shift": add_id()})
    def after_add(build, base=3):
        # This actual default-ID string has the same exact-match meaning as Add above.
        return After(build.child("shift", amount=base * 2))

    @registry.adapter("after", children={"shift": FancyShift})
    def after_fancy(build, base=3):
        return After(build.child("shift", step=base + 2, limit=base * 5))

    return registry


def main() -> None:
    """Run native root optimization, then replay without scoring or model calls."""
    registry = make_registry()
    rows = [dspy.Example(x=x, y=2 * x + 12).with_inputs("x") for x in range(1, 4)]
    evaluator = dspy.Evaluate(
        devset=rows, metric=lambda gold, pred: float(gold.y == pred.y), num_threads=1, display_progress=False
    )
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    study.enqueue_trial({"root": "before", "root::before.a:shift": add_id()})
    best_program, best_score = None, float("-inf")

    def objective(trial):
        nonlocal best_program, best_score
        program = registry.build(Task, trial, base=3)
        score = evaluator(program).score
        if score > best_score:
            best_program, best_score = program, score
        return score

    study.optimize(objective, n_trials=6)
    replayed = registry.build(Task, optuna.trial.FixedTrial(study.best_params), base=3)
    cases = {}
    for parent in ("before", "after"):
        for child in (add_id(), "subtract", "fancy"):
            params = {"root": parent, f"root::{parent}.a:shift": child}
            program = registry.build(Task, optuna.trial.FixedTrial(params), base=3)
            cases[f"{parent}/{child}"] = program(x=3).y
    print(
        json.dumps(
            {"params": study.best_params, "winner": best_program(x=3).y, "replayed": replayed(x=3).y, "cases": cases},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
