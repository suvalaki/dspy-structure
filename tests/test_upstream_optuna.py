"""Retained M0 evidence for native Optuna categorical lifecycle and replay."""

import inspect

import numpy as np
import optuna
import pytest


def test_native_hook_order_sees_prior_params_and_repeated_selection_is_cached():
    events = []

    class RecordingSampler(optuna.samplers.RandomSampler):
        def before_trial(self, study, trial):
            events.append(("before", dict(trial.params)))

        def sample_independent(self, study, trial, param_name, param_distribution):
            events.append((param_name, dict(trial.params)))
            return super().sample_independent(study, trial, param_name, param_distribution)

    study = optuna.create_study(direction="maximize", sampler=RecordingSampler(seed=4))

    def objective(trial):
        first = trial.suggest_categorical("shared::first", ["a", "b"])
        assert trial.suggest_categorical("shared::first", ["a", "b"]) == first
        trial.suggest_categorical("branch::" + first, ["leaf", "expanded"])
        trial.suggest_categorical("singleton", ["only"])
        return 1.0

    study.optimize(objective, n_trials=1)
    selected = study.best_params["shared::first"]
    assert events == [
        ("before", {}),
        ("shared::first", {}),
        ("branch::" + selected, {"shared::first": selected}),
    ]
    assert study.best_params["singleton"] == "only"


def test_fixed_trial_replays_conditional_categoricals_and_checks_missing_values():
    trial = optuna.trial.FixedTrial({"root": "nested", "root::nested.child": "leaf"})
    assert trial.suggest_categorical("root", ["direct", "nested"]) == "nested"
    assert trial.suggest_categorical("root::nested.child", ["leaf", "more"]) == "leaf"
    assert trial.suggest_categorical("root", ["direct", "nested"]) == "nested"
    with pytest.raises(ValueError, match="not found"):
        trial.suggest_categorical("inactive", ["a", "b"])


def test_categorical_distribution_must_remain_identical_for_a_parameter_name():
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: float(trial.suggest_categorical("value", [1, 2])), n_trials=1)
    with pytest.raises(ValueError, match="dynamic value space"):
        study.optimize(lambda trial: float(trial.suggest_categorical("value", [2, 3])), n_trials=1)


def test_arbitrary_weights_require_only_standard_weighted_draw_bridge():
    assert "weights" not in inspect.signature(optuna.samplers.RandomSampler).parameters
    with pytest.raises(TypeError):
        optuna.samplers.RandomSampler(weights=[0.2, 0.8])
    with pytest.raises(TypeError):
        optuna.trial.FixedTrial({"choice": "a"}).suggest_categorical("choice", ["a", "b"], weights=[0.2, 0.8])
    draws = np.random.default_rng(22).choice(["a", "b", "c"], size=10000, p=[0.2, 0.8, 0.0])
    assert abs(np.mean(draws == "a") - 0.2) < 0.02
    assert not np.any(draws == "c")


def test_native_storage_preserves_conditional_params_values_and_user_attributes(tmp_path):
    # Optuna treats its URL as a format template; sandbox temp paths contain braces.
    storage_url = "sqlite:///" + (tmp_path / "study.db").as_posix().replace("{", "{{").replace("}", "}}")
    storages = []
    try:
        initial_storage = optuna.storages.RDBStorage(storage_url)
        storages.append(initial_storage)
        study = optuna.create_study(storage=initial_storage, study_name="upstream", direction="maximize")
        study.enqueue_trial({"root": "nested", "root::nested.child": "leaf"})

        def objective(trial):
            assert trial.suggest_categorical("root", ["direct", "nested"]) == "nested"
            trial.suggest_categorical("root::nested.child", ["leaf", "more"])
            trial.set_user_attr("observations", {"calls": 2})
            return 99.0

        study.optimize(objective, n_trials=1)
        restored_storage = optuna.storages.RDBStorage(storage_url)
        storages.append(restored_storage)
        restored = optuna.load_study(storage=restored_storage, study_name="upstream")
        assert restored.best_value == 99.0
        assert restored.best_params == {"root": "nested", "root::nested.child": "leaf"}
        assert restored.best_trial.user_attrs == {"observations": {"calls": 2}}
    finally:
        for storage in storages:
            storage.remove_session()
            storage.engine.dispose()
