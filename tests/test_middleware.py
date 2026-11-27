"""Context enrichment preserves contracts and uses native history."""

import json
from dataclasses import FrozenInstanceError, replace
from functools import partial

import dspy
import optuna
import pytest

from dspy_structure.decisions import DecisionSpec
from dspy_structure.middleware import (
    ContextEnvironment,
    OptunaHistoryMiddleware,
    ProgramDescriptionMiddleware,
    SourceCodeMiddleware,
    StudyHistory,
    make_context,
)
from dspy_structure.registry import ComponentRegistry


class Contract(dspy.Signature):
    """Immutable nominal contract."""

    text: str = dspy.InputField()
    label: str = dspy.OutputField()


def candidate():
    """Candidate implementation documentation."""
    return dspy.Predict(Contract)


def environment():
    registry = ComponentRegistry()
    registry.register(Contract, candidate, id="a", description="Declared description")
    snapshot = registry.snapshot()
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    frozen = study.get_trials()[-1]
    spec = DecisionSpec("root", "root", Contract, snapshot.components, None, {"active": ["root"]})
    context = make_context(spec, frozen, "maximize validation")
    return context, ContextEnvironment(StudyHistory(study), frozen, snapshot, spec), study, trial


def test_context_has_immutable_core_and_json_only_extensions():
    context, env, _, _ = environment()
    with pytest.raises(FrozenInstanceError):
        context.candidate_ids = ("changed",)
    assert context.candidate_ids == ("a",)
    assert context.signature_name.endswith("Contract")
    assert {field[0] for field in context.fields} == {"text", "label"}
    enriched = context.with_extension("custom", {"facts": [1, 2]})
    assert enriched._core() == context._core()
    assert context.extensions == {}
    assert json.loads(enriched.to_json())["extensions"]["custom"] == {"facts": [1, 2]}
    with pytest.raises(ValueError, match="namespace"):
        context.with_extension("", {})
    with pytest.raises(TypeError):
        context.with_extension("custom", object())
    with pytest.raises(ValueError):
        context.with_extension("custom", float("nan"))
    assert not hasattr(env.study, "optimize")
    assert not hasattr(env.study, "set_user_attr")


def test_history_recent_best_deduplicated_observations_and_isolation():
    context, env, study, trial = environment()
    trial.set_user_attr("scoring_observations", {"fact": ["best observation"]})
    study.tell(trial, 100)
    for score in [10, 20, 30]:
        t = study.ask()
        t.suggest_categorical("root", ["a"])
        study.tell(t, score)
    pruned = study.ask()
    study.tell(pruned, state=optuna.trial.TrialState.PRUNED)
    enriched = OptunaHistoryMiddleware(2)(context, env)
    trials = enriched.extensions["optuna_history"]["trials"]
    assert [record["number"] for record in trials] == [0, 2, 3]
    assert trials[0]["scoring_observations"] == {"fact": ["best observation"]}
    trials[0]["scoring_observations"]["fact"].clear()
    assert study.best_trial.user_attrs["scoring_observations"]["fact"] == ["best observation"]
    assert len(OptunaHistoryMiddleware(10)(context, env).extensions["optuna_history"]["trials"]) == 4
    copies = env.study.get_trials()
    copies[0].user_attrs.clear()
    assert study.best_trial.user_attrs


def test_empty_history():
    context, env, _, _ = environment()
    assert OptunaHistoryMiddleware()(context, env).extensions["optuna_history"]["trials"] == []


def test_descriptions_and_sources_are_explicit_and_bounded(monkeypatch):
    context, env, _, _ = environment()
    assert "source" not in context.to_json()
    described = ProgramDescriptionMiddleware()(context, env)
    assert described.extensions["program_descriptions"]["a"] == {
        "description": "Declared description",
        "docstring": "Candidate implementation documentation.",
    }
    sourced = SourceCodeMiddleware(15)(described, env)
    record = sourced.extensions["factory_source"]["candidates"]["a"]
    assert record == {"source": "def candidate()", "truncated": True}
    assert "may omit" in sourced.extensions["factory_source"]["notice"]

    def unavailable(factory):
        raise OSError("no inspectable source")

    monkeypatch.setattr("dspy_structure.middleware.inspect.getsource", unavailable)
    record = SourceCodeMiddleware()(context, env).extensions["factory_source"]["candidates"]["a"]
    assert record == {"source": None, "unavailable": True}


def _factory_environment(factory):
    registry = ComponentRegistry()
    registry.register(Contract, factory, id="configured", description="Registered configuration")
    snapshot = registry.snapshot()
    _, env, _, _ = environment()
    spec = replace(env.decision, candidates=snapshot.components)
    return make_context(spec, env.trial, "maximize validation"), replace(env, registry=snapshot, decision=spec)


@pytest.mark.parametrize("nested", [False, True])
def test_configured_partial_uses_implementation_docs_and_source_without_bindings(nested):
    calls = []
    secret = "private-constructor-configuration-4739"

    class OpaqueConfiguration:
        def __repr__(self):
            raise AssertionError("Bound configuration must not be formatted")

    class Configured(dspy.Module):
        """Original implementation documentation for semantic enrichment."""

        def __init__(self, token, *, label, hidden):
            super().__init__()
            calls.append(token)
            self.token = token
            self.label = label
            self.hidden = hidden

    factory = partial(Configured, secret, label="configured", hidden=OpaqueConfiguration())
    if nested:
        # A partial with instance attributes retains a genuine nested partial
        # rather than CPython folding its arguments into a single object.
        factory.retain_wrapper = True
        factory = partial(factory)
        assert isinstance(factory.func, partial)
    context, env = _factory_environment(factory)
    assert context.extensions == {}
    assert secret not in context.to_json()
    described = ProgramDescriptionMiddleware()(context, env)
    assert described.extensions["program_descriptions"]["configured"] == {
        "description": "Registered configuration",
        "docstring": "Original implementation documentation for semantic enrichment.",
    }
    sourced = SourceCodeMiddleware()(described, env)
    record = sourced.extensions["factory_source"]["candidates"]["configured"]
    assert "class Configured(dspy.Module):" in record["source"]
    assert "def __init__(self, token, *, label, hidden):" in record["source"]
    assert record["truncated"] is False
    bounded = SourceCodeMiddleware(12)(context, env).extensions["factory_source"]["candidates"]["configured"]
    assert bounded == {"source": record["source"][:12], "truncated": True}
    assert secret not in sourced.to_json()
    assert calls == []


def test_arbitrary_callable_factory_keeps_its_own_metadata_and_is_not_executed():
    class CallableFactory:
        """Callable object's original documentation."""

        func = candidate

        def __call__(self):
            raise AssertionError("Enrichment must not execute a factory")

    context, env = _factory_environment(CallableFactory())
    described = ProgramDescriptionMiddleware()(context, env)
    assert described.extensions["program_descriptions"]["configured"]["docstring"] == (
        "Callable object's original documentation."
    )
    sourced = SourceCodeMiddleware()(described, env)
    assert sourced.extensions["factory_source"]["candidates"]["configured"] == {"source": None, "unavailable": True}


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_invalid_middleware_bounds(value):
    with pytest.raises(ValueError, match="positive integer"):
        SourceCodeMiddleware(value)
    with pytest.raises(ValueError, match="positive integer"):
        OptunaHistoryMiddleware(value)


def test_context_refuses_non_json_and_oversize_direct_extensions():
    context, _, _, _ = environment()
    with pytest.raises(TypeError):
        replace(context, extensions={"bad": object()}).to_json()
    with pytest.raises(ValueError, match="exceeds"):
        context.to_json(max_chars=1)
