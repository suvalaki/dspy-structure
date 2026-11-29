"""Offline experiment lifecycle, observational hooks and application-state isolation."""

import json
import logging
import os
import socket
import subprocess
import sys
import urllib.request
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import dspy
import optuna
import pytest
from cookbook_shared_test_support import Decomposed, Reviewed, RootContract, examples, recipe_with_metric
from pydantic_settings import CliApp

from dspy_structure import Registry, TypedModule
from dspy_structure_cookbook import driver as application
from dspy_structure_cookbook import run
from dspy_structure_cookbook import settings as configuration
from dspy_structure_cookbook.driver import ExperimentData, ExperimentDriver
from dspy_structure_cookbook.reporting import Assessment, CompleteReport, FailureReport, TrialRecord
from dspy_structure_cookbook.settings import RecipeSettings
from dspy_structure_cookbook.strategies import NativeStrategy, SamplerStrategy


def fixture_data():
    """Explicit synthetic partitions and schema-shaped provenance, without loading data."""
    selection, heldout = examples("selection", 2), examples("heldout", 3)

    def partition(rows, split):
        records = [
            {
                "row_index": index,
                "example_id": row.example_id,
                "input_sha256": "offline-fixture-input",
                "content_sha256": "offline-fixture-content",
            }
            for index, row in enumerate(rows)
        ]
        return {
            "source_split": split,
            "row_indices": list(range(len(rows))),
            "example_ids": [row.example_id for row in rows],
            "rows": records,
            "sha256": "offline-fixture-partition",
        }

    provenance = {
        "task": "boolq",
        "dataset": "offline-fixture",
        "revision": "fixture-v1",
        "configuration": None,
        "license": "fixture",
        "dataset_card": "offline-fixture",
        "seed": 7,
        "deduplication": "Explicit synthetic row identities",
        "selection": partition(selection, "selection"),
        "test": partition(heldout, "heldout"),
    }
    return ExperimentData(selection, heldout, provenance)


@pytest.fixture
def make_driver(tmp_path):
    def make(*, recipe=None, callbacks=(), settings=None, strategy=None, load_data=False, data=None, metadata=None):
        recipe = recipe or recipe_with_metric(lambda example, prediction: float(example.answer == prediction.answer))
        settings = settings or RecipeSettings(output=tmp_path, trials=3, selection_size=2, test_size=3)
        return ExperimentDriver(
            recipe,
            settings,
            lm=SimpleNamespace(history=[]),
            counter=run.CallCounter(),
            metadata=metadata or {"model": {"id": "offline-fixture", "digest": "fixture-configuration"}},
            strategy=strategy,
            callbacks=callbacks,
            data=None if load_data else data or fixture_data(),
        )

    return make


def read_report(driver):
    return json.loads(driver.destination.read_text(encoding="utf-8"))


def test_lifecycle_events_follow_native_trial_completion_and_checkpoint_before_observers(make_driver):
    events = []
    phases_at_metric_calls = []

    def metric(example, prediction):
        phases_at_metric_calls.append((driver.phase, example.source_split))
        return float(example.answer == prediction.answer)

    def observe(event):
        events.append(event)
        assert event.recipe == driver.recipe.name
        assert event.report_path == driver.destination
        if event.kind == "trial":
            native = driver.study.trials[event.trial["number"]]
            checkpoint = read_report(driver)
            assert native.state.is_finished()
            assert checkpoint["trials"][native.number] == event.trial
            assert checkpoint["status"] == "selection_in_progress"
            assert "heldout_selected" not in checkpoint

    driver = make_driver(recipe=recipe_with_metric(metric), callbacks=[observe])
    report = driver.run()
    assert [(event.kind, event.phase) for event in events] == [
        ("phase", "configure"),
        ("phase", "selection"),
        ("trial", "selection"),
        ("trial", "selection"),
        ("trial", "selection"),
        ("phase", "finalize"),
        ("phase", "assessment"),
        ("phase", "replay"),
        ("complete", "complete"),
    ]
    assert [event.trial["number"] for event in events if event.kind == "trial"] == [0, 1, 2]
    assert events[-1].objective == 100.0
    assert phases_at_metric_calls == [("selection", "selection")] * 6 + [("assessment", "heldout")] * 12
    assert report == read_report(driver)
    assert report["report_schema"] == 1 and report["status"] == "complete"
    assert report["dataset"] == driver.data.provenance
    assert CompleteReport.__required_keys__ <= report.keys()
    assert all(TrialRecord.__required_keys__ <= trial.keys() for trial in report["trials"])
    assert all(Assessment.__required_keys__ <= result.keys() for result in report["heldout_references"].values())
    assert Assessment.__required_keys__ <= report["heldout_selected"].keys()
    assert report["replay_verified"] is True
    assert isinstance(driver.study.sampler, optuna.samplers.TPESampler)


def test_callback_snapshots_are_independent_and_failures_are_logged_without_exception_text(make_driver, caplog):
    observed = []

    def mutate(event):
        if event.trial is not None:
            event.trial["params"]["root"] = "tampered"
            event.trial["observations"]["rows"][0]["score"] = -99
        with pytest.raises(FrozenInstanceError):
            event.phase = "complete"

    def fail(event):
        raise ValueError("SECRET_CALLBACK_EXCEPTION_DETAIL")

    driver = make_driver(callbacks=[mutate, fail, observed.append])
    with caplog.at_level(logging.WARNING, logger=application.__name__):
        report = driver.run()
    assert report["best_selection_objective"] == 100.0
    assert len(observed) == 9
    for event in observed:
        if event.trial is not None:
            assert event.trial["params"]["root"] != "tampered"
            assert event.trial["observations"]["rows"][0]["score"] in (0.0, 1.0)
    assert all(trial.params["root"] != "tampered" for trial in driver.study.trials)
    assert all(trial["params"]["root"] != "tampered" for trial in read_report(driver)["trials"])
    records = [record for record in caplog.records if record.name == application.__name__]
    assert len(records) == 9
    assert all(record.getMessage() == "Lifecycle callback failed (ValueError)" for record in records)
    assert "SECRET_CALLBACK_EXCEPTION_DETAIL" not in driver.destination.read_text(encoding="utf-8")


def test_constructor_failure_commits_failed_native_trial_then_emits_phase_failure(make_driver):
    class Broken(TypedModule[RootContract]):
        def __init__(self):
            raise RuntimeError("Offline constructor failure")

    recipe = recipe_with_metric(lambda example, prediction: 1.0)
    recipe = replace(recipe, registry=Registry())
    for name, implementation in (("direct", Broken), ("decomposed", Decomposed), ("reviewed", Reviewed)):
        recipe.registry.register(RootContract, implementation, id=name)
        recipe.registry.adapter(name)(lambda build, cls=implementation: cls())
    events = []
    driver = make_driver(recipe=recipe, callbacks=[events.append])
    with pytest.raises(RuntimeError, match="constructor failure"):
        driver.run()
    assert [(event.kind, event.phase) for event in events] == [
        ("phase", "configure"),
        ("phase", "selection"),
        ("trial", "selection"),
        ("failure", "selection"),
    ]
    assert events[2].trial["state"] == "FAIL" and events[2].trial["objective"] is None
    assert events[-1].error_type == "RuntimeError"
    report = read_report(driver)
    assert FailureReport.__required_keys__ <= report.keys()
    assert report["status"] == "failed" and report["failed_phase"] == "selection"
    assert report["trials"][0]["state"] == "FAIL"
    assert "heldout_selected" not in report
    assert not driver.destination.with_suffix(".json.lock").exists()


def test_configure_failure_has_explicit_absent_dataset_and_sanitized_checkpoint(make_driver, caplog, monkeypatch):
    def broken_loader(self, **kwargs):
        raise ValueError("SECRET_DATA_CONFIGURATION_DETAIL")

    driver = make_driver(load_data=True)
    monkeypatch.setattr(type(driver.recipe), "load_splits", broken_loader)
    with caplog.at_level(logging.INFO, logger=application.__name__):
        with pytest.raises(ValueError, match="SECRET_DATA_CONFIGURATION_DETAIL"):
            driver.run()
    report = read_report(driver)
    assert FailureReport.__required_keys__ <= report.keys()
    assert report["dataset"] is None
    assert report["status"] == "failed" and report["failed_phase"] == "configure"
    assert report["error_type"] == "ValueError" and report["trials"] == []
    assert driver.study is None
    assert "SECRET_DATA_CONFIGURATION_DETAIL" not in driver.destination.read_text(encoding="utf-8")
    assert "SECRET_DATA_CONFIGURATION_DETAIL" not in caplog.text


@pytest.mark.parametrize("empty", ["selection", "heldout"])
def test_empty_partitions_fail_before_native_study_creation(make_driver, empty):
    data = replace(fixture_data(), **{empty: []})
    driver = make_driver(data=data)
    with pytest.raises(ValueError, match="must both be nonempty"):
        driver.run()
    report = read_report(driver)
    assert report["failed_phase"] == "configure" and report["dataset"] is None
    assert driver.study is None


def test_driver_loads_only_explicit_recipe_data_once_and_snapshots_input_settings(make_driver, monkeypatch):
    data = fixture_data()
    calls = []

    def load(self, **kwargs):
        calls.append((self.name, kwargs))
        return data.selection, data.heldout, data.provenance

    driver = make_driver(load_data=True)
    monkeypatch.setattr(type(driver.recipe), "load_splits", load)
    report = driver.run()
    assert calls == [("boolq", {"selection_size": 2, "test_size": 3, "seed": 7})]
    data.provenance["dataset"] = "changed-after-run"
    assert report["dataset"]["dataset"] == "offline-fixture"


@pytest.mark.parametrize("phase_method", ["select", "finalize", "assess", "verify_replay"])
def test_phase_methods_reject_unconfigured_experiments(make_driver, phase_method):
    driver = make_driver()
    with pytest.raises(RuntimeError, match="Configure the experiment"):
        getattr(driver, phase_method)()
    assert not driver.destination.exists()


def test_assessment_requires_a_selected_winner(make_driver):
    driver = make_driver()
    driver.configure()
    with pytest.raises(RuntimeError, match="Select and finalize"):
        driver.assess()
    assert read_report(driver)["status"] == "configured"
    assert driver.study.trials[0].state is optuna.trial.TrialState.WAITING


@pytest.mark.parametrize("failed_phase", ["finalize", "assessment", "replay"])
def test_late_failure_retains_completed_trials_and_exact_failed_phase(make_driver, monkeypatch, failed_phase):
    driver = make_driver()
    events = []
    driver.callbacks = (events.append,)

    def fail(*args, **kwargs):
        raise LookupError("SECRET_LATE_PHASE_DETAIL")

    if failed_phase == "finalize":
        original = driver.finalize

        def fail_finalization():
            original()
            fail()

        monkeypatch.setattr(driver, "finalize", fail_finalization)
    elif failed_phase == "assessment":
        original_evaluate = application.evaluate

        def fail_assessment(*args, **kwargs):
            return fail() if driver.phase == "assessment" else original_evaluate(*args, **kwargs)

        monkeypatch.setattr(application, "evaluate", fail_assessment)
    else:
        original = driver.verify_replay

        def fail_reconstruction():
            monkeypatch.setattr(driver.recipe.registry, "build", fail)
            original()

        monkeypatch.setattr(driver, "verify_replay", fail_reconstruction)
    with pytest.raises(LookupError):
        driver.run()
    report = read_report(driver)
    assert report["status"] == "failed" and report["failed_phase"] == failed_phase
    assert report["error_type"] == "LookupError"
    assert len(report["trials"]) == 3
    assert all(trial["state"] == "COMPLETE" for trial in report["trials"])
    assert events[-1].kind == "failure" and events[-1].phase == failed_phase
    assert "SECRET_LATE_PHASE_DETAIL" not in driver.destination.read_text(encoding="utf-8")
    if failed_phase == "replay":
        assert report["heldout_selected"]["quality_percent"] == 100.0
        assert "replay_verified" not in report


def test_driver_and_explicit_overwrite_create_fresh_studies_while_preserving_other_files(make_driver):
    first = make_driver()
    report = first.run()
    original_bytes = first.destination.read_bytes()
    with pytest.raises(RuntimeError, match="single-use"):
        first.run()
    assert first.destination.read_bytes() == original_bytes
    refused = make_driver()
    with pytest.raises(FileExistsError, match="Report exists"):
        refused.run()
    assert refused.study is None
    assert first.destination.read_bytes() == original_bytes
    unrelated = first.destination.parent / "unrelated.txt"
    unrelated.write_text("retained", encoding="utf-8")
    overwrite = make_driver(settings=first.settings.model_copy(update={"overwrite": True}))
    repeated = overwrite.run()
    assert overwrite.study is not first.study
    assert len(overwrite.study.trials) == len(first.study.trials) == 3
    assert repeated["best_params"] == report["best_params"]
    assert unrelated.read_text(encoding="utf-8") == "retained"
    assert not first.destination.with_suffix(".json.lock").exists()


def test_report_reservation_blocks_simultaneous_runs_even_with_overwrite(make_driver):
    driver = make_driver()
    driver.settings.overwrite = True
    lock = driver.destination.with_suffix(".json.lock")
    with run.reserve_report(driver.destination):
        with pytest.raises(FileExistsError):
            driver.run()
        assert lock.exists()
        assert driver.study is None
    assert not lock.exists()


def test_run_reservation_preserves_previous_artifacts_and_releases_owned_lock_on_errors(tmp_path):
    previous = tmp_path / "previous.json"
    previous.write_bytes(b'{"measurement":"unchanged"}\n')
    original = previous.read_bytes()
    lock = tmp_path / ".run.lock"
    with pytest.raises(FileExistsError, match="not empty"):
        with run.reserve_run(tmp_path):
            pytest.fail("A nonempty run root must not start implicitly")
    assert previous.read_bytes() == original and not lock.exists()
    with pytest.raises(InterruptedError):
        with run.reserve_run(tmp_path, overwrite=True):
            assert lock.exists()
            with pytest.raises(FileExistsError):
                with run.reserve_run(tmp_path, overwrite=True):
                    pytest.fail("Overwrite does not authorize concurrent ownership")
            assert lock.exists()
            raise InterruptedError("Fixture interruption")
    assert previous.read_bytes() == original and not lock.exists()


@pytest.mark.parametrize("disk", [False, True])
def test_native_cache_restores_previous_object_and_scope_configuration_after_error(tmp_path, monkeypatch, disk):
    previous = vars(dspy)["cache"]
    directory = tmp_path / "explicit-native-cache" if disk else None
    closed = []
    with pytest.raises(InterruptedError):
        with run.native_cache(directory):
            scoped = vars(dspy)["cache"]
            assert scoped is not previous
            assert scoped.enable_memory_cache is True
            assert scoped.enable_disk_cache is disk
            if disk:
                assert scoped.disk_cache_dir == str(directory)
                original_close = scoped.disk_cache.close

                def close_owned_cache():
                    closed.append(directory)
                    original_close()

                monkeypatch.setattr(scoped.disk_cache, "close", close_owned_cache)
            raise InterruptedError("Fixture interruption")
    assert vars(dspy)["cache"] is previous
    assert closed == ([directory] if disk else [])


def test_native_cache_restores_previous_object_even_if_owned_disk_cleanup_fails(tmp_path, monkeypatch):
    previous = vars(dspy)["cache"]
    with pytest.raises(OSError, match="Fixture close failure"):
        with run.native_cache(tmp_path / "cache"):
            scoped = vars(dspy)["cache"]
            original_close = scoped.disk_cache.close

            def close_then_fail():
                original_close()
                raise OSError("Fixture close failure")

            monkeypatch.setattr(scoped.disk_cache, "close", close_then_fail)
    assert vars(dspy)["cache"] is previous


def test_native_cache_restores_absence_without_initializing_the_lazy_default():
    previous = vars(dspy).pop("cache")
    try:
        with pytest.raises(ValueError):
            with run.native_cache():
                assert "cache" in vars(dspy)
                raise ValueError("Fixture failure")
        assert "cache" not in vars(dspy)
    finally:
        dspy.cache = previous


def test_native_sampler_strategies_validate_names_and_borrow_supplied_sampler():
    with pytest.raises(ValueError, match="random or tpe"):
        NativeStrategy("unknown")
    random_strategy, tpe_strategy = NativeStrategy("random"), NativeStrategy("tpe")
    assert random_strategy.startup_trials is None and tpe_strategy.startup_trials == 2
    assert isinstance(random_strategy.create_sampler(7), optuna.samplers.RandomSampler)
    assert isinstance(tpe_strategy.create_sampler(7), optuna.samplers.TPESampler)
    sampler = optuna.samplers.RandomSampler(seed=23)
    strategy = SamplerStrategy("explicit", sampler)
    assert strategy.create_sampler(99) is sampler
    assert strategy.name == "explicit" and strategy.startup_trials is None


def test_settings_and_metadata_are_captured_when_the_driver_is_created(make_driver, tmp_path):
    settings = RecipeSettings(output=tmp_path, trials=3, selection_size=2, test_size=3)
    metadata = {"model": {"id": "offline-fixture", "digest": "fixture-configuration"}}
    driver = make_driver(settings=settings, metadata=metadata)
    settings.trials, settings.seed = 8, 22
    metadata["model"]["id"] = "modified-after-creation"
    report = driver.run()
    assert report["conditions"]["trials"] == 3 and report["conditions"]["seed"] == 7
    assert len(report["trials"]) == 3
    assert driver.destination.name == "tpe-seed7.json"
    assert report["environment"]["model"]["id"] == "offline-fixture"


def test_callback_interrupt_propagates_after_native_trial_commit_and_retains_failure(make_driver):
    def interrupt(event):
        if event.kind == "trial":
            raise KeyboardInterrupt("Offline interruption")

    driver = make_driver(callbacks=[interrupt])
    with pytest.raises(KeyboardInterrupt):
        driver.run()
    report = read_report(driver)
    assert report["status"] == "failed" and report["failed_phase"] == "selection"
    assert report["error_type"] == "KeyboardInterrupt"
    assert [trial["state"] for trial in report["trials"]] == ["COMPLETE", "WAITING", "WAITING"]
    assert len(driver.study.trials) == 3
    assert driver.study.trials[0].state is optuna.trial.TrialState.COMPLETE
    assert not driver.destination.with_suffix(".json.lock").exists()


def test_registry_is_fixed_during_selection_and_reference_replay(make_driver):
    attempts = []

    def change_registry(event):
        if event.kind == "phase" and event.phase == "finalize":
            with pytest.raises(RuntimeError):
                driver.recipe.registry.register(RootContract, Decomposed, id="late")
            attempts.append(True)

    driver = make_driver(callbacks=[change_registry])
    report = driver.run()
    assert attempts == [True]
    assert report["replay_verified"] is True


def test_named_extra_metrics_are_reported_without_changing_native_objective():
    invocations = []

    class Answer(dspy.Module):
        def forward(self, context, question):
            if question == "failure":
                raise RuntimeError("Synthetic prediction failure")
            return dspy.Prediction(answer="yes")

    def auxiliary(example, prediction):
        invocations.append(example.example_id)
        return 0.5

    rows = [
        dspy.Example(context="Fixture", question=question, answer="yes", example_id=question).with_inputs(
            "context", "question"
        )
        for question in ("success", "failure")
    ]
    recipe = replace(
        recipe_with_metric(lambda example, prediction: float(example.answer == prediction.answer)),
        extra_metrics={"agreement": auxiliary},
    )
    result = run.evaluate(Answer(), rows, recipe, SimpleNamespace(history=[]), run.CallCounter())
    assert result["quality_percent"] == 50.0
    assert result["additional_metric_percents"] == {"agreement": 25.0}
    assert [row["additional_metrics"] for row in result["rows"]] == [{"agreement": 0.5}, {"agreement": 0.0}]
    assert invocations == ["success"]


def test_logging_is_configured_only_by_explicit_cli_setup(monkeypatch):
    calls = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))
    run.configure_logging("WARNING")
    assert calls == [{"level": "WARNING", "format": "%(levelname)s %(name)s: %(message)s"}]
    script = """
import logging
import dspy
before = tuple(logging.getLogger().handlers)
import dspy_structure_cookbook.run
import dspy_structure_cookbook.driver
import dspy_structure_cookbook.settings
assert tuple(logging.getLogger().handlers) == before
assert not logging.getLogger("dspy_structure_cookbook.driver").handlers
"""
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("fail_loading", [False, True])
def test_explicit_execute_uses_real_native_lm_setup_and_restores_caller_state_on_success_or_failure(
    tmp_path, monkeypatch, fail_loading
):
    data = fixture_data()
    active_lms, closed_lms, loads = [], [], []
    previous_cache = vars(dspy)["cache"]
    outer_adapter = dspy.ChatAdapter()

    def forbidden(*args, **kwargs):
        raise AssertionError("This deterministic application must not access a provider or dotenv file")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(configuration, "dotenv_values", forbidden)
    monkeypatch.setenv("OPENAI_API_KEY", "AMBIENT_SECRET_MUST_NOT_BE_USED")
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__MODEL", "ambient-model-must-not-be-used")
    environment = dict(os.environ)
    original_close = dspy.LM.close

    def close(lm):
        closed_lms.append(lm)
        original_close(lm)

    monkeypatch.setattr(dspy.LM, "close", close)

    def metric(example, prediction):
        active_lm = dspy.settings.lm
        assert isinstance(active_lm, dspy.LM)
        assert active_lm.model == "openai/offline-fixture"
        assert active_lm.kwargs["api_base"] == "https://offline.invalid/v1"
        assert active_lm.kwargs["api_key"] == "cookbook-no-key"
        assert len(active_lm.callbacks) == 1 and isinstance(active_lm.callbacks[0], run.CallCounter)
        assert isinstance(dspy.settings.adapter, dspy.JSONAdapter)
        assert dspy.settings.max_history_size == 100000
        assert vars(dspy)["cache"] is not previous_cache
        active_lms.append(active_lm)
        return float(example.answer == prediction.answer)

    recipe = recipe_with_metric(metric)

    def load(self, **kwargs):
        loads.append(kwargs)
        if fail_loading:
            raise ValueError("Offline dataset fixture unavailable")
        return data.selection, data.heldout, data.provenance

    monkeypatch.setattr(type(recipe), "load_splits", load)
    settings = RecipeSettings(
        run=True,
        output=tmp_path,
        selection_size=2,
        test_size=3,
        trials=3,
        task={"model": "offline-fixture", "base_url": "https://offline.invalid/v1"},
    )
    destination = tmp_path / "boolq" / "tpe-seed7.json"
    with dspy.context(lm=None, adapter=outer_adapter, max_history_size=31):
        if fail_loading:
            with pytest.raises(ValueError, match="fixture unavailable"):
                run.execute_recipe(settings, recipe)
            report = json.loads(destination.read_text(encoding="utf-8"))
            assert report["status"] == "failed" and report["failed_phase"] == "configure"
            assert report["dataset"] is None and active_lms == []
        else:
            report = run.execute_recipe(settings, recipe)
            assert report["status"] == "complete" and report["replay_verified"] is True
            assert report["heldout_selected"]["quality_percent"] == 100.0
            assert active_lms and all(lm is closed_lms[0] for lm in active_lms)
        assert dspy.settings.lm is None
        assert dspy.settings.adapter is outer_adapter
        assert dspy.settings.max_history_size == 31
    assert vars(dspy)["cache"] is previous_cache
    assert len(closed_lms) == 1 and isinstance(closed_lms[0], dspy.LM)
    assert loads == [{"selection_size": 2, "test_size": 3, "seed": 7}]
    assert dict(os.environ) == environment
    assert not (tmp_path / ".run.lock").exists()
    original_bytes = destination.read_bytes()
    assert b"AMBIENT_SECRET_MUST_NOT_BE_USED" not in original_bytes
    with pytest.raises(FileExistsError, match="not empty"):
        run.execute_recipe(settings, recipe)
    assert destination.read_bytes() == original_bytes
    assert len(closed_lms) == 1 and len(loads) == 1


def test_recipe_without_explicit_dataset_fails_before_work():
    recipe = recipe_with_metric(lambda example, prediction: 1.0)
    with pytest.raises(ValueError, match="does not declare a dataset contract"):
        recipe.load_splits()


@pytest.mark.parametrize("names", [[], ["boolq", "boolq"], ["unlisted-task"]])
def test_catalog_native_cli_rejects_invalid_task_sets_before_import_or_execution(monkeypatch, names):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid task selection must fail before recipe import/execution")

    monkeypatch.setattr(run, "build_recipe", forbidden)
    monkeypatch.setattr(run, "execute_recipe", forbidden)
    with pytest.raises(ValueError, match="distinct recipe names"):
        CliApp.run(run.CatalogSettings, cli_args=["--tasks", json.dumps(names)])


def test_catalog_native_cli_dispatches_only_explicit_requested_recipes_and_outputs(tmp_path, monkeypatch):
    actions = []

    def build(name):
        actions.append(("build", name))
        return SimpleNamespace(name=name)

    def execute(settings, recipe):
        actions.append(("execute", recipe.name))
        assert settings.output == tmp_path / recipe.name
        assert settings.run is True
        assert settings.selection_size == 5

    monkeypatch.setattr(run, "build_recipe", build)
    monkeypatch.setattr(run, "execute_recipe", execute)
    CliApp.run(
        run.CatalogSettings,
        cli_args=["--run", "--tasks", "boolq,sst2", "--selection-size", "5", "--output", str(tmp_path)],
    )
    assert actions == [("build", "boolq"), ("execute", "boolq"), ("build", "sst2"), ("execute", "sst2")]


def test_catalog_default_task_compatibility_uses_native_cli_and_stays_offline(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cookbook", "--list"])
    run.main(default_tasks=("boolq",))
    assert capsys.readouterr().out.splitlines() == ["boolq"]


def test_failed_post_evaluation_observation_retains_entered_metric_count(make_driver):
    def broken_observation(example, prediction):
        raise RuntimeError("Observation calculation failed")

    recipe = replace(
        recipe_with_metric(lambda example, prediction: float(example.answer == prediction.answer)),
        extra_metrics={"broken": broken_observation},
    )
    driver = make_driver(recipe=recipe)
    with pytest.raises(RuntimeError, match="Observation calculation failed"):
        driver.run()
    trial = driver.study.trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.user_attrs["metric_calls"] == len(driver.data.selection)
    assert read_report(driver)["selection_metric_calls"] == len(driver.data.selection)
    assert read_report(driver)["trials"][0]["observations"] == {}
