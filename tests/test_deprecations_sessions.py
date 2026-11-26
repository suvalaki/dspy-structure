"""Legacy session shims warn while supported configuration stays warning-free."""

import warnings

import dspy
import optuna
import pytest

from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule, register
from dspy_structure.errors import LegacyAPIWarning
from dspy_structure.sampler import DecisionSampler
from tests.test_middleware import environment
from tests.test_sampler import decision, registry
from tests.test_upstream_decision import provider_lm


@pytest.mark.parametrize("method", ["bind", "unbind", "register", "clear_trial", "get_diagnostics"])
def test_legacy_sampler_lifecycle_warns_and_preserves_behavior(method):
    lm = provider_lm("generative")
    sampler = DecisionSampler(lm=lm)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    spec = decision(snapshot)
    try:
        if method != "bind":
            sampler._bind(study, snapshot, "objective", track_stats=True)
            sampler._register(0, spec)
            sampler._diagnostics[0] = {"root": {"selected": "a"}}
        arguments = {
            "bind": (study, snapshot, "objective", True),
            "unbind": (),
            "register": (1, spec),
            "clear_trial": (0,),
            "get_diagnostics": (0,),
        }
        with pytest.warns(LegacyAPIWarning, match=rf"DecisionSampler\.{method}\(\).+StructuralOptimizer") as emitted:
            result = getattr(sampler, method)(*arguments[method])
        assert len(emitted) == 1
        assert issubclass(emitted[0].category, DeprecationWarning)
        assert emitted[0].filename == __file__
        if method == "bind":
            assert sampler._session == (study, snapshot, "objective", True)
        elif method == "unbind":
            assert sampler._session is None
            assert sampler._catalog == sampler._diagnostics == {}
        elif method == "register":
            assert sampler._catalog[1]["root"] is spec
        elif method == "clear_trial":
            assert 0 not in sampler._catalog
            assert sampler._get_diagnostics(0) == {}
        else:
            assert result == {"root": {"selected": "a"}}
            result["root"]["selected"] = "b"
            assert sampler._get_diagnostics(0)["root"]["selected"] == "a"
        if method != "get_diagnostics":
            assert result is None
    finally:
        sampler._unbind()
        lm.close()


def test_legacy_context_core_warns_and_preserves_immutable_projection():
    context, _, _, _ = environment()
    with pytest.warns(LegacyAPIWarning, match=r"DecisionContext\.core\(\).+with_extension") as emitted:
        projection = context.core()
    assert len(emitted) == 1
    assert emitted[0].filename == __file__
    assert projection == context._core()
    assert isinstance(projection, tuple)
    assert context.with_extension("application", {"fact": 1})._core() == projection


def test_private_compilation_scope_and_native_hooks_emit_no_legacy_warnings():
    lm = provider_lm("generative")
    try:
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always", LegacyAPIWarning)
            sampler = DecisionSampler(lm=lm, history=False, seed=7)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            snapshot = registry()
            with sampler._compilation_session(study, snapshot, "objective"):
                trial = study.ask()
                sampler._register(trial.number, decision(snapshot))
                assert 0 <= trial.suggest_float("temperature", 0, 1) <= 1
                sampler.reseed_rng()
                assert sampler._get_diagnostics(trial.number) == {}
                sampler._clear_trial(trial.number)
        assert not [item for item in emitted if issubclass(item.category, LegacyAPIWarning)]
        assert sampler._session is None
    finally:
        lm.close()


def test_high_level_semantic_compile_emits_no_session_deprecations():
    class Value(dspy.Signature):
        x: int = dspy.InputField()
        y: int = dspy.OutputField()

    components = ComponentRegistry()

    @register(id="increment", registry=components)
    class Increment(TypedModule[Value]):
        def forward(self, x):
            return dspy.Prediction(y=x + 1)

    lm = provider_lm("generative")
    try:
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always", LegacyAPIWarning)
            sampler = DecisionSampler(lm=lm, history=False, seed=7)
            optimizer = StructuralOptimizer(
                registry=components,
                metric=lambda example, prediction: float(example.y == prediction.y),
                sampler=sampler,
                max_full_evals=1,
                num_threads=1,
            )
            winner = optimizer.compile(Increment(), valset=[dspy.Example(x=2, y=3).with_inputs("x")])
        assert winner(x=4).y == 5
        assert optimizer.study.best_value == 100.0
        assert not [item for item in emitted if issubclass(item.category, LegacyAPIWarning)]
        assert sampler.decision_calls == 0  # Singleton choice: no provider request.
    finally:
        lm.close()
