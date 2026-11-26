"""Bounded history copying and exception-safe semantic compilation scope."""

import optuna
import pytest

from dspy_structure.middleware import OptunaHistoryMiddleware
from dspy_structure.sampler import DecisionSampler
from tests.test_middleware import environment
from tests.test_sampler import decision, registry
from tests.test_upstream_decision import provider_lm


def test_builtin_history_copies_only_recent_and_best_records(monkeypatch):
    context, env, study, first = environment()
    study.tell(first, 100)
    for number in range(1, 30):
        trial = study.ask()
        study.tell(trial, number)
    copied_records = []

    class TrackedList(list):
        def __deepcopy__(self, memo):
            copied_records.append(self[0])
            return list(self)

    # In-memory native storage permits application objects; tracking their copies
    # distinguishes a bounded read from copying every completed trial first.
    records = study.get_trials(deepcopy=False)
    for record in records:
        record.user_attrs["scoring_observations"] = TrackedList([record.number])
    queries = []
    native_query = study.get_trials

    def query(*, deepcopy=True, states=None):
        queries.append(deepcopy)
        return native_query(deepcopy=deepcopy, states=states)

    monkeypatch.setattr(study, "get_trials", query)
    enriched = OptunaHistoryMiddleware(max_trials=2)(context, env)
    assert queries == [False]
    assert set(copied_records) == {0, 28, 29}
    assert [record["number"] for record in enriched.extensions["optuna_history"]["trials"]] == [0, 28, 29]
    copied_records.clear()
    copies = env.study.get_trials()
    assert queries[-1] is True
    assert set(copied_records) == set(range(30))
    copies[0].user_attrs.clear()
    assert study.best_trial.user_attrs["scoring_observations"] == [0]


def test_compilation_session_clears_metadata_and_diagnostics_after_exception():
    lm = provider_lm("generative")
    sampler = DecisionSampler(lm=lm)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    snapshot = registry()
    try:
        with pytest.raises(RuntimeError, match="application failure"):
            with sampler._compilation_session(study, snapshot, "objective", track_stats=True):
                sampler._register(0, decision(snapshot))
                sampler._diagnostics[0] = {"root": {"selected": "a"}}
                assert sampler._session is not None
                raise RuntimeError("application failure")
        assert sampler._session is None
        assert sampler._catalog == {}
        assert sampler._get_diagnostics(0) == {}
        with sampler._compilation_session(study, snapshot, "next objective"):
            assert sampler._session is not None
        assert sampler._session is None
    finally:
        lm.close()
