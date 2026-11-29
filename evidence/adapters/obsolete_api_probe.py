"""Focused executable absence/rejection audit; run with source or installed Python."""

import importlib
import inspect
import json
import pkgutil
import socket
import sys
import urllib.request
from functools import partial
from pathlib import Path

import dotenv
import dotenv.main


def forbidden(*args, **kwargs):
    raise AssertionError("The audit must not use network or dotenv")


socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden
socket.create_connection = forbidden
urllib.request.urlopen = forbidden
for module in (dotenv, dotenv.main):
    for name in ("dotenv_values", "find_dotenv", "load_dotenv"):
        setattr(module, name, forbidden)

dspy = importlib.import_module("dspy")
optuna = importlib.import_module("optuna")
dspy_structure = importlib.import_module("dspy_structure")
registry_module = importlib.import_module("dspy_structure.registry")
Build, Registry, TypedModule = (getattr(dspy_structure, name) for name in ("Build", "Registry", "TypedModule"))

dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
removed_modules = (
    "annotations",
    "budget",
    "choice",
    "configuration",
    "decisions",
    "discovery",
    "errors",
    "legacy_contracts",
    "middleware",
    "module_state",
    "optimizer",
    "policy",
    "resolver",
    "scoring",
    "static_inference",
)
removed_symbols = (
    "ComponentRegistry",
    "ComponentSpec",
    "ModuleChoice",
    "register",
    "get_default_registry",
    "fixed",
    "configure",
    "constructor_defaults",
    "registry_scope",
    "resolve_program",
    "StructuralOptimizer",
    "ScoringStrategy",
    "ScoringResult",
    "ProgramScoring",
    "EvaluationContext",
    "ContextMiddleware",
    "DecisionContext",
    "OptunaHistoryMiddleware",
    "ProgramDescriptionMiddleware",
    "SourceCodeMiddleware",
    "ContractError",
    "LegacyAPIWarning",
    "StaticInferenceError",
)
assert set(dspy_structure.__all__) == {"Registry", "Build", "TypedModule", "DecisionSampler"}
assert "__getattr__" not in vars(dspy_structure) and "__dir__" not in vars(dspy_structure)
for name in removed_symbols:
    assert not hasattr(dspy_structure, name), name
for name in ("ComponentRegistry", "ComponentSpec", "register", "get_default_registry", "registry_scope"):
    assert not hasattr(registry_module, name), name
for suffix in removed_modules:
    name = f"dspy_structure.{suffix}"
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        assert error.name == name, (name, error.name)
    else:
        raise AssertionError(f"Obsolete module remains importable: {name}")
modules = sorted(item.name for item in pkgutil.iter_modules(dspy_structure.__path__))
assert modules == ["registry", "sampler", "typed_module"], modules
expected_parameters = {
    Registry.register: ("self", "signature", "implementation", "id", "children", "description"),
    Registry.adapter: ("self", "implementation", "children"),
    Registry.build: ("self", "signature", "trial", "kwargs"),
    Build.child: ("self", "name", "kwargs"),
}
for function, expected in expected_parameters.items():
    assert tuple(inspect.signature(function).parameters) == expected
assert tuple(registry_module.Candidate.__dataclass_fields__) == (
    "id",
    "signature",
    "implementation",
    "children",
    "description",
)


class Task(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


class Step(dspy.Signature):
    x: int = dspy.InputField()
    y: int = dspy.OutputField()


events = []


class Leaf(TypedModule[Step]):
    def __init__(self, amount):
        super().__init__()
        events.append("leaf constructed")
        self.amount = amount

    def forward(self, x):
        return dspy.Prediction(y=x + self.amount)


class Parent(TypedModule[Task]):
    def __init__(self, operation):
        super().__init__()
        events.append("parent constructed")
        self.operation = operation

    def forward(self, x):
        return self.operation(x=x)


rejections = []


def rejects(label, call):
    try:
        call()
    except TypeError as error:
        rejections.append({"case": label, "error": str(error)})
    else:
        raise AssertionError(f"Removed call accepted: {label}")


def old_factory(build, **kwargs):
    events.append("obsolete factory executed")
    return Leaf(**kwargs)


for label, value in (
    ("function factory registration", old_factory),
    ("lambda factory registration", lambda build: Leaf(1)),
    ("partial factory registration", partial(Leaf, amount=1)),
):
    empty = Registry()
    rejects(label, lambda empty=empty, value=value: empty.register(Step, value, id="old"))
    assert not empty.components
rejects("builder keyword registration", lambda: Registry().register(Step, builder=old_factory, id="old"))
rejects("registration constructor overlay", lambda: Registry().register(Step, Leaf, init_kwargs={"amount": 1}))
assert not events, events

registry = Registry()
registry.register(Step, Leaf, id="leaf")
registry.register(Task, Parent, id="parent", children={"step": Step})


@registry.adapter(Leaf)
def leaf(build, *, amount):
    return Leaf(amount)


@registry.adapter(Parent, children={"step": Step})
def fallback(build, *, base):
    raise AssertionError("Exact adapter must dominate the contract fallback")


trial = optuna.trial.FixedTrial({"root": "parent", "root::parent.a:step": "leaf"})


@registry.adapter("parent", children={"step": Leaf})
def exact(build, *, base):
    assert trial.params == {"root": "parent", "root::parent.a:step": "leaf"}
    assert not events
    rejects("child repeated positional Signature", lambda: build.child("step", Step, amount=base))
    rejects("child positional construction input", lambda: build.child("step", base))
    child = build.child("step", amount=base + 1)
    return Parent(child)


assert not events
program = registry.build(Task, trial, base=3)
assert type(program) is Parent and type(program.operation) is Leaf
assert program(x=2).y == 6
assert events == ["leaf constructed", "parent constructed"], events
assert not any(
    isinstance(value, (Build, Registry, optuna.Trial, optuna.trial.FixedTrial)) for value in vars(program).values()
)

fallback_registry = Registry()
fallback_registry.register(Step, Leaf, id="leaf")
fallback_registry.register(Task, Parent, id="parent", children={"step": Step})
fallback_registry.adapter(Leaf)(leaf)


@fallback_registry.adapter(Parent, children={"step": Step})
def supported_fallback(build, *, base):
    return Parent(build.child("step", amount=base))


fallback_program = fallback_registry.build(Task, optuna.trial.FixedTrial(trial.params), base=3)
assert fallback_program(x=2).y == 5
unadapted = Registry()
unadapted.register(Step, Leaf, id="leaf")
before = list(events)
try:
    unadapted.build(Step, optuna.trial.FixedTrial({"root": "leaf"}), amount=1)
except ValueError as error:
    assert "No applicable adapter" in str(error)
else:
    raise AssertionError("No implicit class/factory construction may remain")
assert events == before

expected_root = Path(sys.argv[1]).resolve()
source = Path(dspy_structure.__file__).resolve()
assert source.is_relative_to(expected_root), (source, expected_root)
print(
    json.dumps(
        {
            "python": sys.version.split()[0],
            "source": str(source),
            "exports": dspy_structure.__all__,
            "importable_submodules": modules,
            "removed_modules_not_importable": len(removed_modules),
            "removed_top_level_symbols_absent": len(removed_symbols),
            "removed_call_rejections": rejections,
            "supported_contract_fallback_and_exact_specialisation": "pass",
            "selection_before_construction": "pass",
            "no_implicit_constructor_fallback": "pass",
            "ordinary_native_execution": "pass",
            "network_and_dotenv": "blocked",
        },
        indent=2,
    )
)
