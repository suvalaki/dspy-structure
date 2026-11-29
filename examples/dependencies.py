"""Lazy application resources shared only within one native program build.

This lesson uses deterministic fake pools, never a database/provider/network.
Root Pair has Branch children, and Nested branches have Sql/Local grandchildren.
Structural selection/dispatch happens before construction; resources are requested
only while selected adapters execute. ExitStack is application-owned cleanup.
"""

import json
from contextlib import ExitStack
from dataclasses import dataclass, field

import dspy
import optuna

from dspy_structure import Registry, TypedModule


class Task(dspy.Signature):
    """Sum two selected branch results."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Branch(dspy.Signature):
    """Compute one branch result."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Operation(dspy.Signature):
    """Increment an integer through a selected implementation."""

    x: int = dspy.InputField()
    y: int = dspy.OutputField()


@dataclass(frozen=True)
class PoolConfig:
    """Ordinary provider settings bound by the application, not sampled."""

    increment: int = 1


class FakePool:
    """A context-managed fake resource whose lifetime belongs to the caller."""

    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.closed = True

    def query(self, x):
        if self.closed:
            raise RuntimeError("The application closed this pool")
        return x + self.config.increment


class Unavailable:
    """Declared resource used to demonstrate memoized provider failure."""


@dataclass
class Ledger:
    """Observable deterministic fixture counters, never optimizer state."""

    calls: dict[str, int] = field(default_factory=dict)
    opened: list[FakePool] = field(default_factory=list)

    def called(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1


class Sql(TypedModule[Operation]):
    """A pre-existing strategy receiving an explicit pool constructor argument."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, x):
        return dspy.Prediction(y=self.pool.query(x))


class Local(TypedModule[Operation]):
    """A resource-free alternative with equivalent fixture behavior."""

    def forward(self, x):
        return dspy.Prediction(y=x + 1)


class LocalBranch(TypedModule[Branch]):
    """A branch with no selected grandchildren or resources."""

    def forward(self, x):
        return dspy.Prediction(y=x + 1)


class Nested(TypedModule[Branch]):
    """A parent may share the same pool as its selected Sql grandchild."""

    def __init__(self, operation, pool=None):
        super().__init__()
        self.operation = operation
        self.pool = pool

    def forward(self, x):
        return self.operation(x=x)


class Reporting(TypedModule[Branch]):
    """Another branch requests a different named pool of the same type."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, x):
        return dspy.Prediction(y=self.pool.query(x))


class Failing(TypedModule[Branch]):
    """Its explicit adapter deliberately fails before returning a module."""

    def forward(self, x):
        raise RuntimeError("Construction must fail before this can execute")


class Pair(TypedModule[Task]):
    """An ordinary parent holding independently selected branches."""

    def __init__(self, left, right):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self, x):
        return dspy.Prediction(y=self.left(x=x).y + self.right(x=x).y)


def make_registry(stack: ExitStack, ledger: Ledger) -> Registry:
    """Declare resources separately; provider settings live in normal closures."""
    registry = Registry()
    registry.register(Task, Pair, id="pair", children={"left": Branch, "right": Branch})
    registry.register(Branch, LocalBranch, id="local-branch")
    registry.register(Branch, Nested, id="nested", children={"operation": Operation})
    registry.register(Branch, Reporting, id="reporting")
    registry.register(Branch, Failing, id="failing")
    registry.register(Operation, Sql, id="sql")
    registry.register(Operation, Local, id="local")

    # Dependencies are named resources, not Signature portfolios or trial params.
    registry.dependency(PoolConfig)  # Unique provided type can be requested by type.
    registry.dependency(FakePool, id="primary_db")
    registry.dependency(FakePool, id="reporting_db")
    registry.dependency(Unavailable, id="unavailable")

    @registry.adapter(PoolConfig)
    def configuration(build):
        ledger.called("config")
        return PoolConfig(increment=1)

    @registry.adapter("primary_db")
    def primary(build):
        ledger.called("primary_db")
        pool = stack.enter_context(FakePool("primary_db", build.shared(PoolConfig)))
        ledger.opened.append(pool)
        return pool

    @registry.adapter("reporting_db")
    def reporting_pool(build):
        ledger.called("reporting_db")
        pool = stack.enter_context(FakePool("reporting_db", build.shared(PoolConfig)))
        ledger.opened.append(pool)
        return pool

    @registry.adapter("unavailable")
    def unavailable(build):
        ledger.called("unavailable")
        build.shared("primary_db")
        raise RuntimeError("Deliberate provider failure")

    @registry.adapter(Pair)
    def pair(build):
        return Pair(build.child("left"), build.child("right"))

    @registry.adapter(LocalBranch)
    def local_branch(build):
        return LocalBranch()

    @registry.adapter(Nested)
    def nested(build):
        return Nested(build.child("operation"))

    @registry.adapter(Nested, children={"operation": Sql})
    def nested_sql(build):
        # Parent and grandchild independently request the same canonical resource.
        return Nested(build.child("operation"), pool=build.shared("primary_db"))

    @registry.adapter(Sql)
    def sql(build):
        # FakePool has two IDs: shared(FakePool) would be ambiguous, so name it.
        return Sql(build.shared("primary_db"))

    @registry.adapter(Local)
    def local(build):
        return Local()

    @registry.adapter(Reporting)
    def reporting(build):
        return Reporting(build.shared("reporting_db"))

    @registry.adapter(Failing)
    def failing(build):
        failures = []
        for _ in range(2):
            try:
                build.shared("unavailable")
            except RuntimeError as error:
                failures.append(error)
        # Explicit repeated requests observe a cached failure, not provider retry.
        assert len(failures) == 2 and ledger.calls["unavailable"] == 1
        raise failures[-1]

    return registry


def parameters(left="nested", right="nested", *, left_operation="sql", right_operation="sql") -> dict:
    """Return explicit paths for the fixed declared hierarchy."""
    params = {"root": "pair", "root::pair.a:left": left, "root::pair.a:right": right}
    if left == "nested":
        params["root::pair.a:left::nested.a:operation"] = left_operation
    if right == "nested":
        params["root::pair.a:right::nested.a:operation"] = right_operation
    return params


def run_example() -> dict:
    """Verify lazy sharing, isolated caches, native trials/replay and cleanup."""
    ledger = Ledger()
    with ExitStack() as stack:
        registry = make_registry(stack, ledger)
        local_params = parameters(right="local-branch", left_operation="local")
        local = registry.build(Task, optuna.trial.FixedTrial(local_params))
        assert local(x=2).y == 6 and ledger.calls == {}  # Zero providers for local-only execution.

        sql_params = parameters()
        first = registry.build(Task, optuna.trial.FixedTrial(sql_params))
        assert first.left.pool is first.left.operation.pool is first.right.pool is first.right.operation.pool
        assert ledger.calls == {"primary_db": 1, "config": 1}
        first_sql_calls = dict(ledger.calls)
        second = registry.build(Task, optuna.trial.FixedTrial(sql_params))
        assert second.left.pool is second.right.pool and second.left.pool is not first.left.pool
        assert ledger.calls == {"primary_db": 2, "config": 2}  # New cache for each build.

        mixed = registry.build(Task, optuna.trial.FixedTrial(parameters(right="reporting")))
        assert mixed.left.pool is not mixed.right.pool
        assert mixed.left.pool.config is mixed.right.pool.config
        assert {mixed.left.pool.name, mixed.right.pool.name} == {"primary_db", "reporting_db"}
        assert all(not pool.closed for pool in ledger.opened)
        sharing_counts = dict(ledger.calls)
    assert all(pool.closed for pool in ledger.opened)

    # Retain and use evaluated winners while the caller's resources are still open.
    optimized = Ledger()
    with ExitStack() as stack:
        registry = make_registry(stack, optimized)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
        study.enqueue_trial(local_params)
        study.enqueue_trial(sql_params)
        rows = [dspy.Example(x=x, y=2 * (x + 1)).with_inputs("x") for x in (1, 2)]
        metric_calls = 0

        def metric(gold, prediction):
            nonlocal metric_calls
            metric_calls += 1
            return float(gold.y == prediction.y)

        evaluate = dspy.Evaluate(devset=rows, metric=metric, num_threads=1, display_progress=False)
        best_program, best_score = None, float("-inf")

        def objective(trial):
            nonlocal best_program, best_score
            program = registry.build(Task, trial)
            score = evaluate(program).score
            if score > best_score:
                best_program, best_score = program, score
            return score

        study.optimize(objective, n_trials=2)  # Queued trials verify mechanics, not search quality.
        before_replay = metric_calls
        replayed = registry.build(Task, optuna.trial.FixedTrial(study.best_params))
        assert replayed(x=3).y == best_program(x=3).y == 8
        assert metric_calls == before_replay == 4
        assert study.trials[0].params == local_params
        assert study.trials[1].params == sql_params  # Shared resources add no categorical parameters.
    assert all(pool.closed for pool in optimized.opened)

    # A failed provider may already have opened another dependency. Core does not
    # own cleanup; the application's ExitStack closes it even when build raises.
    failed = Ledger()
    try:
        with ExitStack() as stack:
            registry = make_registry(stack, failed)
            registry.build(Task, optuna.trial.FixedTrial(parameters(left="local-branch", right="failing")))
    except RuntimeError as error:
        assert str(error) == "Deliberate provider failure"
    else:
        raise AssertionError("The deliberately failing provider must propagate")
    assert failed.calls == {"unavailable": 1, "primary_db": 1, "config": 1}
    assert len(failed.opened) == 1 and failed.opened[0].closed
    return {
        "local_provider_calls": 0,
        "first_sql_build_calls": first_sql_calls,
        "sharing_provider_calls": sharing_counts,
        "separate_build_caches": True,
        "metric_calls": metric_calls,
        "best_params": study.best_params,
        "failed_provider_attempts": failed.calls["unavailable"],
        "caller_closed_every_pool": all(pool.closed for pool in [*ledger.opened, *optimized.opened, *failed.opened]),
    }


def main() -> None:
    """Run the deterministic resource lifetime lesson."""
    print(json.dumps(run_example(), indent=2))


if __name__ == "__main__":
    main()
