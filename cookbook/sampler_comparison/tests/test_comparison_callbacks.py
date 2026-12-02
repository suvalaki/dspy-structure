"""Explicit campaign callbacks compose terminal work without hidden retries."""

import builtins
import json

import pytest
from comparison_test_support import NativeProviderFactory, rows, settings

from dspy_structure_cookbook_sampler_comparison import run, study
from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
from dspy_structure_cookbook_sampler_comparison.callbacks import CampaignContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings


def configured(tmp_path):
    return settings(
        run=True, selection_size=1, test_size=1, seeds=[7], trials=1, target_percent=None, output=tmp_path / "campaign"
    )


def load(**kwargs):
    return rows(), rows("heldout"), {}


def test_direct_execution_has_no_implicit_plotting_callback(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "dspy_structure_cookbook_sampler_comparison.plots" or name.startswith("matplotlib"):
            raise AssertionError("No artifact callback was enabled")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    options = configured(tmp_path)
    report = run.execute(options, data_loader=load, lm_factory=factory, decision_lm_factory=factory)
    assert report.status == "complete"
    assert not (options.output / "plots").exists()
    assert (options.output / "campaign.json").is_file()


def test_explicit_campaign_end_hooks_run_once_in_reverse_registration_order(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    options = configured(tmp_path)
    events = []

    class BeforePlots(RunnerCallback):
        def on_campaign_end(self, context, result):
            assert isinstance(context, CampaignContext) and isinstance(result, run.CampaignReport)
            assert context.output == options.output
            assert context.conditions == options.public_settings()
            assert (context.output / "plots" / "aggregate_best_score.png").is_file()
            events.append(("before", result.status))

    class AfterPlots(RunnerCallback):
        def on_campaign_end(self, context, result):
            assert not (context.output / "plots").exists()
            events.append(("after", result.status))

    report = run.execute(
        options,
        data_loader=load,
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(BeforePlots(), StudyArtifactsCallback(), AfterPlots()),
    )
    assert events == [("after", "complete"), ("before", "complete")]
    assert report.status == "complete"


def test_campaign_end_context_and_results_are_detached_per_callback(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    options = configured(tmp_path)
    seen = []

    class Observe(RunnerCallback):
        def on_campaign_end(self, context, result):
            seen.append((context.conditions["task"]["model"], result.runs[0].best_params["root"]))

    class Mutate(RunnerCallback):
        def on_campaign_end(self, context, result):
            context.conditions["task"]["model"] = "callback-local mutation"
            result.runs[0].best_params["root"] = "callback-local mutation"

    report = run.execute(
        options,
        data_loader=load,
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(Observe(), Mutate()),
    )
    assert seen == [(options.task.model, report.runs[0].best_params["root"])]
    assert "callback-local mutation" not in (options.output / "campaign.json").read_text()
    assert options.task.model == "offline-task"


@pytest.mark.parametrize("application_failure", [False, True])
def test_all_terminal_hooks_are_attempted_once_and_primary_error_is_preserved(
    monkeypatch, tmp_path, application_failure
):
    factory = NativeProviderFactory(monkeypatch)
    options = configured(tmp_path)
    events = []
    primary = ValueError("original application failure")
    secondary = RuntimeError("terminal callback failure")

    def failing_load(**kwargs):
        if application_failure:
            raise primary
        return load()

    class First(RunnerCallback):
        def on_campaign_end(self, context, result):
            events.append(("first", result.status, result.error_type))

    class Fails(RunnerCallback):
        def on_campaign_end(self, context, result):
            events.append(("fails", result.status, result.error_type))
            raise secondary

    class Last(RunnerCallback):
        def on_campaign_end(self, context, result):
            events.append(("last", result.status, result.error_type))

    with pytest.raises(ValueError if application_failure else RuntimeError) as caught:
        run.execute(
            options,
            data_loader=failing_load,
            lm_factory=factory,
            decision_lm_factory=factory,
            callbacks=(First(), Fails(), Last()),
        )
    assert caught.value is (primary if application_failure else secondary)
    assert [event[0] for event in events] == ["last", "fails", "first"]
    assert events[-1][1:] == ("failed", "ValueError" if application_failure else "RuntimeError")
    saved = run.CampaignReport.model_validate_json((options.output / "campaign.json").read_text())
    assert saved.status == "failed" and saved.error_type == events[-1][2]
    assert not (options.output / ".run.lock").exists()
    assert len(factory.closed) == len(factory.clients)
    if application_failure:
        assert not factory.requests
        assert any("RuntimeError" in note for note in caught.value.__notes__)


def test_inspection_does_not_execute_explicit_terminal_callbacks(monkeypatch, capsys):
    class Forbidden(RunnerCallback):
        def on_campaign_end(self, context, result):
            raise AssertionError("Inspection cannot run terminal callbacks")

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection cannot load data or create models")

    result = run.execute(
        ComparisonSettings(),
        data_loader=forbidden,
        lm_factory=forbidden,
        decision_lm_factory=forbidden,
        callbacks=(Forbidden(), StudyArtifactsCallback()),
    )
    assert isinstance(result, run.Plan)
    capsys.readouterr()


@pytest.mark.parametrize("entrypoint", ["settings", "study"])
def test_cookbook_entrypoints_explicitly_enable_the_artifact_callback(monkeypatch, tmp_path, entrypoint):
    calls = []

    def execute(options, **kwargs):
        calls.append((options, kwargs))

    if entrypoint == "settings":
        monkeypatch.setattr(run, "execute", execute)
        ComparisonSettings().cli_cmd()
    else:
        monkeypatch.setattr(study, "execute", execute)
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"run": True}))
        study.main(["--settings-file", str(path), "--cache-dir", str(tmp_path / "unused-cache")])
        assert not (tmp_path / "unused-cache").exists()
    assert len(calls) == 1 and calls[0][0].run is False
    assert isinstance(calls[0][1]["callbacks"], tuple)
    assert len(calls[0][1]["callbacks"]) == 1
    assert isinstance(calls[0][1]["callbacks"][0], StudyArtifactsCallback)
