"""The actual native campaign, its offline inspection and durable typed artifacts."""

import builtins
import csv
import io
import json
import runpy
import sys

import dspy
import optuna
import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from dspy.utils.exceptions import LMProviderError
from pydantic import ValidationError

from dspy_structure import DecisionSampler
from dspy_structure_cookbook_ag_news.comparison import comparison_catalog
from dspy_structure_cookbook_sampler_comparison import run
from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
from dspy_structure_cookbook_sampler_comparison.callbacks import RunnerCallback
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings, MLflowSettings


def data_loader(selection_size, test_size, seed):
    return rows("selection", selection_size), rows("heldout", test_size), {}


def executing(tmp_path, **kwargs):
    defaults = {"run": True, "selection_size": 1, "test_size": 1, "seeds": [0], "output": tmp_path, "trials": 2}
    defaults.update(kwargs)
    return settings(**defaults)


def test_default_and_list_inspection_never_prepare_data_or_models(capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection cannot create clients, resolve credentials or load data")

    for configured in (ComparisonSettings(), ComparisonSettings(run=True, list=True)):
        plan = run.execute(configured, data_loader=forbidden, lm_factory=forbidden, decision_lm_factory=forbidden)
        assert isinstance(plan, run.Plan)
        assert len(plan.configurations) == 39 and len(plan.blocks) == 10
        assert all(set(block.policies) == set(run.POLICIES) for block in plan.blocks)
        rendered = json.loads(capsys.readouterr().out)
        assert rendered["target_percent"] is None
        assert rendered["task"]["cache"] is True and rendered["decision"]["cache"] is False
        assert "api_key" not in json.dumps(rendered)


def test_inspection_does_not_import_optional_tracking_even_when_enabled(monkeypatch, capsys):
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "mlflow" or name.startswith("mlflow."):
            raise AssertionError("Inspection cannot initialize tracking")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    report = run.execute(ComparisonSettings(mlflow=MLflowSettings(enabled=True)))
    assert isinstance(report, run.Plan) and report.mlflow.enabled
    capsys.readouterr()


def test_campaign_passes_callbacks_to_each_native_run(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    events = []

    class Observe(RunnerCallback):
        def on_run_start(self, context):
            events.append((context.policy, context.seed, "start"))

        def on_trial_end(self, context, study, trial, result):
            events.append((context.policy, context.seed, result.score))

        def on_run_end(self, context, result):
            events.append((context.policy, context.seed, "end"))

    report = run.execute(
        executing(tmp_path),
        data_loader=data_loader,
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=[Observe()],
    )
    assert events == [(item.policy, item.seed, stage) for item in report.runs for stage in ("start", 100, "end")]


def test_plan_pairs_and_randomises_order_without_mutating_seeds_or_model_configuration():
    configured = ComparisonSettings(seeds=[2, 5, 9], target_percent=85)
    first, second = run.make_plan(configured), run.make_plan(configured)
    assert first == second
    assert [block.seed for block in first.blocks] == [2, 5, 9]
    assert len({block.policies for block in first.blocks}) > 1
    assert first.task.seed == configured.task.seed == 7
    assert first.target_percent == 85 and first.tpe_startup_trials == 10
    assert first.tpe_group and first.tpe_multivariate
    changed = run.make_plan(ComparisonSettings(order_seed=41, seeds=[2, 5, 9]))
    assert changed.blocks != first.blocks
    assert changed.portfolio_fingerprint == first.portfolio_fingerprint
    assert run.Plan.model_validate_json(first.model_dump_json()) == first
    assert any("feasibility" in note for note in run.make_plan(ComparisonSettings(trials=2)).notes)


@pytest.mark.parametrize("task_cache,decision_cache", [(False, False), (True, False), (False, True), (True, True)])
def test_plan_records_native_cache_flags_without_overrides(task_cache, decision_cache):
    configured = ComparisonSettings(task={"cache": task_cache}, decision={"cache": decision_cache})
    plan = run.make_plan(configured)
    assert plan.task.cache is task_cache and plan.decision.cache is decision_cache
    assert run.Plan.model_validate_json(plan.model_dump_json()) == plan


def test_campaign_native_paired_runs_and_csv_roundtrip(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    configured = executing(tmp_path, seeds=[3, 7])
    report = run.execute(
        configured,
        data_loader=data_loader,
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(StudyArtifactsCallback(),),
    )
    assert isinstance(report, run.CampaignReport)
    assert report.status == "complete" and report.observed_runs == report.planned_runs == 6
    assert set(report.data) == {3, 7}
    assert all(identity.source == "injected" for identity in report.data.values())
    assert [(item.seed, item.policy, item.order) for item in report.runs] == [
        (block.seed, policy, order) for block in report.plan.blocks for order, policy in enumerate(block.policies)
    ]
    assert all(item.attempts == item.completed_evaluations == 1 for item in report.runs)
    assert len({id(client) for client in factory.clients}) == len(factory.clients) == 8
    assert len(factory.closed) == len(factory.clients)
    assert all(pair == (False, True) for pair in factory.cache_states)
    assert report.plan.task.seed == configured.task.seed
    assert all(context["history"] == [] for context in factory.contexts)
    assert all("HELDOUT_PASSAGE" not in json.dumps(context) for context in factory.contexts)
    assert run.CampaignReport.model_validate_json((tmp_path / "campaign.json").read_text()) == report
    assert {path.name for path in tmp_path.iterdir()} == {
        "plan.json",
        "campaign.json",
        "trials.csv",
        "runs.csv",
        "summaries.csv",
        "attainment.csv",
        "plots",
    }
    assert {path.name for path in (tmp_path / "plots").iterdir()} == {
        "aggregate_best_score.png",
        "aggregate_best_score.svg",
        "seed_panels.png",
        "seed_panels.svg",
        "curves.csv",
        "aggregate_curves.csv",
    }
    for filename, count in (("trials.csv", 6), ("runs.csv", 6), ("summaries.csv", 3)):
        assert len(list(csv.DictReader(io.StringIO((tmp_path / filename).read_text())))) == count
    assert len(report.summaries) == 3 and all(item.n_runs == 2 for item in report.summaries)


def test_native_baseline_duplicates_are_evaluated_and_decision_architectures_are_unique(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    selection, heldout = rows(), rows("heldout")
    for row in selection:
        row.answer = "sports"  # The trusted provider fixture returns world, so the target cannot be met.

    def load(**kwargs):
        return selection, heldout, {}

    create = optuna.create_study

    def repeat_native_baselines(**kwargs):
        study = create(**kwargs)
        if not isinstance(kwargs["sampler"], DecisionSampler):
            for _ in range(3):
                study.enqueue_trial(comparison_catalog()[0])
        return study

    monkeypatch.setattr(optuna, "create_study", repeat_native_baselines)

    report = run.execute(
        executing(tmp_path, trials=3), data_loader=load, lm_factory=factory, decision_lm_factory=factory
    )
    semantic = next(item for item in report.runs if item.policy == "decision")
    assert semantic.attempts == semantic.completed_evaluations == 3
    assert len({trace.params["root"] for trace in semantic.trials}) == 3
    for baseline in (item for item in report.runs if item.policy != "decision"):
        assert baseline.attempts == baseline.completed_evaluations == 3
        assert all(trace.params == comparison_catalog()[0] for trace in baseline.trials)
    assert not semantic.reached_target and semantic.trials_to_target is None
    assert all(summary.n_runs == 1 and summary.n_hits == 0 for summary in report.summaries)


def test_budget_only_campaign_keeps_every_attempt_and_null_target_fields(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    report = run.execute(
        executing(tmp_path, seeds=[7, 17], target_percent=None, trials=3),
        data_loader=data_loader,
        lm_factory=factory,
        decision_lm_factory=factory,
    )
    assert report.status == "complete" and report.observed_runs == 6
    assert report.plan.schema_version == report.schema_version == 5
    assert report.plan.selection_granularity == "complete_architecture"
    assert report.plan.decision_exclusion == "completed_architectures"
    assert len(report.plan.architectures) == 39
    assert all(item.attempts == 3 and item.termination == "attempt_limit" for item in report.runs)
    assert all(item.reached_target is item.trials_to_target is None for item in report.runs)
    assert report.attainment == [] and (tmp_path / "attainment.csv").read_text() == ""
    assert all(item.n_runs == 2 and item.n_hits is item.attainment_percent is None for item in report.summaries)
    assert all(item.mean_best_score_percent == item.mean_heldout_score_percent == 100 for item in report.summaries)
    assert len(list(csv.DictReader(io.StringIO((tmp_path / "trials.csv").read_text())))) == 18
    assert run.CampaignReport.model_validate_json((tmp_path / "campaign.json").read_text()) == report


@pytest.mark.parametrize("defect", ["size", "overlap", "normalised_overlap", "gold_input", "label", "blank"])
def test_bad_data_checkpoints_failure_before_clients(monkeypatch, tmp_path, defect):
    factory = NativeProviderFactory(monkeypatch)

    def invalid(**kwargs):
        selection, heldout = rows(), rows("heldout")
        if defect == "size":
            selection = []
        elif defect in {"overlap", "normalised_overlap"}:
            heldout[0].context = selection[0].context
            if defect == "normalised_overlap":
                heldout[0].context = "  " + heldout[0].context.lower() + "  "
        elif defect == "gold_input":
            selection[0] = selection[0].with_inputs("context", "question", "answer")
        elif defect == "label":
            selection[0].answer = "not-an-ag-news-label"
        else:
            selection[0].context = " "
        return selection, heldout, {}

    with pytest.raises(ValueError):
        run.execute(executing(tmp_path), data_loader=invalid, lm_factory=factory, decision_lm_factory=factory)
    report = run.CampaignReport.model_validate_json((tmp_path / "campaign.json").read_text())
    assert report.status == "failed" and report.error_type == "ValueError" and report.observed_runs == 0
    assert report.summaries == report.attainment == [] and report.data == {}
    assert factory.clients == [] and not (tmp_path / ".run.lock").exists()


def test_data_ids_fallback_and_failed_loader_are_reported(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)

    def fail(**kwargs):
        raise OSError("fixture failure")

    with pytest.raises(OSError):
        run.execute(executing(tmp_path), data_loader=fail, lm_factory=factory, decision_lm_factory=factory)
    report = run.CampaignReport.model_validate_json((tmp_path / "campaign.json").read_text())
    assert report.status == "failed" and report.error_type == "OSError" and factory.clients == []
    a, b = [
        [
            dspy.Example(**{key: value for key, value in row.items() if key != "example_id"}).with_inputs(
                "context", "question"
            )
        ]
        for row in (rows()[0], rows("heldout")[0])
    ]
    identity = run._data_identity(a, b, "injected", data_seed=7)
    assert identity.selection_ids == ("selection:0",) and identity.heldout_ids == ("heldout:0",)


def test_artifact_overwrite_is_explicit_and_preserves_unrelated_files(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    marker = tmp_path / "unrelated.txt"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        run.execute(executing(tmp_path), data_loader=data_loader, lm_factory=factory, decision_lm_factory=factory)
    assert factory.clients == [] and marker.read_text() == "preserve"
    report = run.execute(
        executing(tmp_path, overwrite=True), data_loader=data_loader, lm_factory=factory, decision_lm_factory=factory
    )
    assert report.status == "complete" and marker.read_text() == "preserve"
    assert not (tmp_path / ".run.lock").exists()


def test_programmer_failure_keeps_failed_native_run_and_aborted_campaign(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch, probabilities={"wrong-label": 1.0})
    with pytest.raises(LMProviderError):
        run.execute(
            executing(tmp_path, order_seed=4), data_loader=data_loader, lm_factory=factory, decision_lm_factory=factory
        )
    report = run.CampaignReport.model_validate_json((tmp_path / "campaign.json").read_text())
    assert report.status == "failed" and report.observed_runs < report.planned_runs
    failed = report.runs[-1]
    assert failed.policy == "decision" and failed.termination == "programmer_error"
    assert failed.trials[0].state == "FAIL"
    assert sum(request["semantic"] for request in factory.requests) == 1


def test_campaign_report_rejects_dropped_runs_and_invalid_denominators():
    plan = run.make_plan(ComparisonSettings())
    with pytest.raises(ValidationError, match="retain every"):
        run.CampaignReport(status="complete", plan=plan, planned_runs=30, observed_runs=0)
    with pytest.raises(ValidationError, match="observed_runs"):
        run.CampaignReport(status="failed", plan=plan, planned_runs=0, observed_runs=1)


def test_native_cli_inspection_and_errors_are_safe(capsys, monkeypatch):
    run.main([])
    assert len(json.loads(capsys.readouterr().out)["configurations"]) == 39
    with pytest.raises(ValidationError):
        run.main(["--run"])
    monkeypatch.setattr(run, "main", lambda: (_ for _ in ()).throw(RuntimeError("private-fixture-details")))
    with pytest.raises(SystemExit) as error:
        run.cli()
    assert error.value.code == 1


def test_module_entrypoint_inspects_without_execution(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dspy-cookbook-sampler-comparison"])
    runpy.run_module("dspy_structure_cookbook_sampler_comparison", run_name="__main__")
    assert len(json.loads(capsys.readouterr().out)["configurations"]) == 39


def test_expected_provider_failures_remain_in_complete_campaign(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch, statuses=[503])
    report = run.execute(executing(tmp_path), data_loader=data_loader, lm_factory=factory, decision_lm_factory=factory)
    assert report.status == "complete" and report.observed_runs == report.planned_runs == 3
    failures = [item for item in report.runs if item.termination == "provider_error"]
    assert len(failures) == 1 and failures[0].attempts == 1 and failures[0].completed_evaluations == 0
    assert sum(summary.n_runs for summary in report.summaries) == 3


def test_pinned_loader_entrypoint_is_injected_at_data_boundary(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    seen = []

    def load(**kwargs):
        seen.append(kwargs)
        return rows(), rows("heldout"), {}

    monkeypatch.setattr(run, "load_splits", load)
    report = run.execute(
        executing(tmp_path, seeds=[2, 5]), data_loader=load, lm_factory=factory, decision_lm_factory=factory
    )
    assert all(identity.source == "pinned_dataset" for identity in report.data.values())
    assert set(report.data) == {2, 5}
    assert seen == [
        {"selection_size": 1, "test_size": 1, "seed": 9},
        {"selection_size": 1, "test_size": 1, "seed": 12},
    ]


def test_empty_csv_has_no_invented_rows():
    assert run._csv([]) == ""
