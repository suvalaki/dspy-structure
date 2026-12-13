"""Native objectives, paired datasets, failure accounting and cache reuse."""

import json
from contextlib import contextmanager

import dspy
import optuna
import pytest
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError

from dspy_structure_cookbook_hotpotqa import run
from dspy_structure_cookbook_hotpotqa.callbacks import Callback
from dspy_structure_cookbook_hotpotqa.data import load_data
from dspy_structure_cookbook_hotpotqa.portfolio import architecture_catalog, build_comparison
from dspy_structure_cookbook_hotpotqa.reporting import EvaluationReport, StudyReport


def invoke(settings, provider, **kwargs):
    return run.execute(settings, lm_factory=provider, decision_lm_factory=provider, **kwargs)


def test_native_all_three_samplers_share_per_seed_data_and_record_real_scores(hotpot_settings, native_providers):
    calls = []

    def loader(path, **kwargs):
        calls.append(kwargs)
        return load_data(path, **kwargs)

    settings = hotpot_settings(seeds=[3, 4], data_seed=20)
    report = invoke(settings, native_providers, data_loader=loader)
    assert isinstance(report, StudyReport)
    assert report.status == "completed"
    assert len(report.runs) == 6
    assert calls == [
        {"selection_size": 2, "test_size": 2, "seed": 23},
        {"selection_size": 2, "test_size": 2, "seed": 24},
    ]
    assert set(report.data) == {3, 4}
    assert report.data[3].data_seed == 23 and report.data[4].data_seed == 24
    assert report.data[3].selection_sha256 != report.data[4].selection_sha256
    catalog = architecture_catalog()
    for result in report.runs:
        assert result.best_score == result.heldout.answer_f1 == 100
        assert result.heldout.supporting_f1 == result.heldout.valid_predictions / result.heldout.examples * 100 == 100
        assert [attempt.number for attempt in result.attempts] == [0, 1]
        assert all(
            attempt.state == "COMPLETE" and attempt.score == attempt.incumbent == 100 for attempt in result.attempts
        )
        assert all(attempt.configuration == catalog[attempt.architecture] for attempt in result.attempts)
    assert len(native_providers.clients) == len(native_providers.closed) == 8
    assert dspy.cache.enable_memory_cache and not dspy.cache.enable_disk_cache
    native = [payload for url, payload in native_providers.requests if url.endswith("/v1/systemone")]
    assert len(native) == 4
    assert [len(payload["questions"]["selection"]["criteria"]) for payload in native] == [192, 191, 192, 191]
    assert [len(payload["state"]["inputs"]["evidence"]["history"]) for payload in native] == [0, 1, 0, 1]
    assert all("qa-" not in json.dumps(payload) and "New York City" not in json.dumps(payload) for payload in native)
    assert (settings.output / "study.json").is_file()
    # Raw execution has no implicit plotting callback.
    assert not list(settings.output.glob("*.png"))
    assert report.artifacts == []


def test_native_task_cache_reuses_shared_component_outputs_across_fresh_builds(hotpot_settings, native_providers):
    settings = hotpot_settings()
    portfolio = build_comparison()
    example = load_data(settings.data_file, selection_size=2, test_size=2, seed=3).selection[0]
    task = native_providers(settings.task)
    try:
        with dspy.context(lm=task, adapter=dspy.JSONAdapter()):
            first = portfolio.registry.build(
                portfolio.root_signature, optuna.trial.FixedTrial({"root": "all-raw-direct-none"})
            )
            second = portfolio.registry.build(
                portfolio.root_signature, optuna.trial.FixedTrial({"root": "all-raw-direct-support"})
            )
            assert first(**example.inputs()).answer == "New York City"
            first_requests = len(native_providers.requests)
            assert second(**example.inputs()).answer == "New York City"
            # A different complete architecture reuses its direct-answer child;
            # only its added verification call reaches the native provider.
            assert len(native_providers.requests) == first_requests + 1
            assert second(**example.inputs()).answer == "New York City"
            assert len(native_providers.requests) == first_requests + 1
    finally:
        task.close()


def test_inspection_never_reads_data_or_builds_models_or_enters_callbacks(hotpot_settings):
    class Forbidden(Callback):
        def scope(self, context):
            raise AssertionError("Inspection cannot enter callbacks")

    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection cannot perform I/O")

    configured = hotpot_settings(run=False)
    result = run.execute(configured, callbacks=(Forbidden(),), data_loader=forbidden, lm_factory=forbidden)
    assert result["architecture_count"] == len(result["architectures"]) == 192
    assert not configured.output.exists()


def test_failed_attempt_is_checkpointed_and_clients_close(hotpot_settings, native_providers, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("invalid task result")

    monkeypatch.setattr(run, "evaluate", fail)
    configured = hotpot_settings()
    with pytest.raises(ValueError, match="invalid task result"):
        invoke(configured, native_providers)
    checkpoint = StudyReport.model_validate_json((configured.output / "study.json").read_text())
    assert checkpoint.status == "failed" and checkpoint.error_type == "ValueError"
    assert len(checkpoint.runs) == len(checkpoint.runs[0].attempts) == 1
    attempt = checkpoint.runs[0].attempts[0]
    assert attempt.state == "FAIL" and attempt.score is attempt.evaluation is attempt.incumbent is None
    assert checkpoint.runs[0].best_score is checkpoint.runs[0].heldout is None
    assert len(native_providers.clients) == len(native_providers.closed)


def test_pruned_attempt_counts_without_a_score_and_search_continues(hotpot_settings, native_providers, monkeypatch):
    evaluate = run.evaluate
    count = 0

    def prune_first(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 1:
            raise optuna.TrialPruned("offline pruning")
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(run, "evaluate", prune_first)
    report = invoke(hotpot_settings(), native_providers)
    attempts = report.runs[0].attempts
    assert [attempt.state for attempt in attempts] == ["PRUNED", "COMPLETE"]
    assert attempts[0].score is attempts[0].incumbent is None
    assert attempts[1].score == attempts[1].incumbent == 100
    assert report.runs[0].heldout.answer_f1 == 100


def test_callback_scopes_and_records_are_ordered_and_unwind_in_reverse(hotpot_settings, native_providers):
    events = []

    class Observe(Callback):
        def __init__(self, name):
            self.name = name

        @contextmanager
        def scope(self, context):
            events.append(("start", self.name, context.kind))
            try:
                yield
            finally:
                events.append(("end", self.name, context.kind))

        def record(self, context, report):
            events.append(("record", self.name, context.kind))

    invoke(hotpot_settings(trials=1), native_providers, callbacks=(Observe("outer"), Observe("inner")))
    assert events[:2] == [("start", "outer", "study"), ("start", "inner", "study")]
    assert events[-4:] == [
        ("record", "inner", "study"),
        ("record", "outer", "study"),
        ("end", "inner", "study"),
        ("end", "outer", "study"),
    ]
    for kind in ("study", "optimization", "trial", "heldout"):
        filtered = [event[:2] for event in events if event[2] == kind]
        assert filtered == [
            ("start", "outer"),
            ("start", "inner"),
            ("record", "inner"),
            ("record", "outer"),
            ("end", "inner"),
            ("end", "outer"),
        ] * (1 if kind == "study" else 3)


def test_callback_failure_fails_campaign_but_preserves_actual_native_trial_state(
    hotpot_settings, native_providers, monkeypatch
):
    studies = []
    create_study = optuna.create_study

    def capture(*args, **kwargs):
        study = create_study(*args, **kwargs)
        studies.append(study)
        return study

    monkeypatch.setattr(optuna, "create_study", capture)

    class Fail(Callback):
        def record(self, context, report):
            if context.kind == "trial":
                raise RuntimeError("callback failed")

    configured = hotpot_settings(trials=1)
    with pytest.raises(RuntimeError, match="callback failed"):
        invoke(configured, native_providers, callbacks=(Fail(),))
    saved = StudyReport.model_validate_json((configured.output / "study.json").read_text())
    assert saved.status == "failed"
    attempt = saved.runs[0].attempts[0]
    assert studies[0].trials[0].state == optuna.trial.TrialState.COMPLETE
    assert attempt.state == "COMPLETE" and attempt.score == attempt.incumbent == 100
    assert saved.runs[0].best_score == 100 and saved.runs[0].heldout is None


def test_primary_error_survives_terminal_callback_failure(hotpot_settings, native_providers, monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        raise ValueError("primary task failure")

    class Fail(Callback):
        def record(self, context, report):
            calls.append(context.kind)
            raise RuntimeError("secondary logging failure")

    monkeypatch.setattr(run, "evaluate", fail)
    with pytest.raises(ValueError, match="primary task failure") as caught:
        invoke(hotpot_settings(trials=1), native_providers, callbacks=(Fail(),))
    assert set(calls) == {"trial", "optimization", "study"}
    assert any("record failed" in note for note in caught.value.__notes__)


def test_output_directory_cannot_overwrite_an_existing_study(hotpot_settings, native_providers):
    configured = hotpot_settings()
    configured.output.mkdir()
    sentinel = configured.output / "keep.txt"
    sentinel.write_text("prior study")
    with pytest.raises(FileExistsError):
        invoke(configured, native_providers)
    assert sentinel.read_text() == "prior study" and native_providers.clients == []


def test_evaluation_reports_invalid_citations_without_hidden_reruns(hotpot_settings):
    class InvalidCitation(dspy.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, question, context):
            self.calls += 1
            return dspy.Prediction(answer="New York City", supporting_facts=[("Missing paragraph", 50)])

    configured = hotpot_settings()
    examples = load_data(configured.data_file, selection_size=2, test_size=2, seed=3).selection
    program = InvalidCitation()
    result = run.evaluate(program, examples)
    assert program.calls == result.examples == 2
    assert result.answer_f1 == result.answer_em == 100
    assert result.valid_predictions == result.supporting_f1 == result.joint_f1 == 0


def test_primary_error_survives_callback_scope_cleanup(hotpot_settings, native_providers, monkeypatch):
    class CleanupFailure(Callback):
        @contextmanager
        def scope(self, context):
            try:
                yield
            finally:
                raise OSError("secondary scope cleanup")

    def fail(*args, **kwargs):
        raise ValueError("primary task failure")

    monkeypatch.setattr(run, "evaluate", fail)
    with pytest.raises(ValueError, match="primary task failure") as caught:
        invoke(hotpot_settings(), native_providers, callbacks=(CleanupFailure(),))
    assert any("cleanup" in note.lower() for note in caught.value.__notes__)


def test_primary_error_survives_owned_model_cleanup(hotpot_settings, native_providers, monkeypatch):
    def factory(config):
        client = native_providers(config)
        close = client.close

        def fail_after_close():
            close()
            raise OSError("secondary model cleanup")

        client.close = fail_after_close
        return client

    def fail(*args, **kwargs):
        raise ValueError("primary task failure")

    monkeypatch.setattr(run, "evaluate", fail)
    with pytest.raises(ValueError, match="primary task failure") as caught:
        invoke(hotpot_settings(), factory)
    assert any("cleanup" in note.lower() for note in caught.value.__notes__)


def test_callback_pruning_exception_is_not_a_normal_pruned_task(hotpot_settings, native_providers):
    class CallbackPrune(Callback):
        def record(self, context, report):
            if context.kind == "trial":
                raise optuna.TrialPruned("bad logging callback")

    configured = hotpot_settings()
    with pytest.raises(RuntimeError, match=r"[Cc]allback"):
        invoke(configured, native_providers, callbacks=(CallbackPrune(),))
    saved = StudyReport.model_validate_json((configured.output / "study.json").read_text())
    assert saved.status == "failed" and saved.error_type == "RuntimeError"
    assert len(saved.runs[0].attempts) == 1
    assert saved.runs[0].attempts[0].state == "COMPLETE"


def test_all_pruned_attempts_count_and_skip_assessment(hotpot_settings, native_providers, monkeypatch):
    def prune(*args, **kwargs):
        raise optuna.TrialPruned("no score")

    monkeypatch.setattr(run, "evaluate", prune)
    result = invoke(hotpot_settings(), native_providers)
    assert result.status == "completed"
    for optimization in result.runs:
        assert len(optimization.attempts) == 2
        assert all(attempt.state == "PRUNED" and attempt.score is None for attempt in optimization.attempts)
        assert optimization.best_score is optimization.heldout is None
    choices = [payload for url, payload in native_providers.requests if url.endswith("/v1/systemone")]
    assert [len(payload["questions"]["selection"]["criteria"]) for payload in choices] == [192, 192]
    assert all(payload["state"]["inputs"]["evidence"]["history"] == [] for payload in choices)


def test_trial_scope_start_failure_is_a_failed_native_attempt(hotpot_settings, native_providers):
    class StartFailure(Callback):
        @contextmanager
        def scope(self, context):
            if context.kind == "trial":
                raise OSError("trial scope start")
            yield

    configured = hotpot_settings()
    with pytest.raises(OSError, match="trial scope start"):
        invoke(configured, native_providers, callbacks=(StartFailure(),))
    result = StudyReport.model_validate_json((configured.output / "study.json").read_text())
    assert result.status == "failed" and len(result.runs[0].attempts) == 1
    assert result.runs[0].attempts[0].state == "FAIL"
    assert result.runs[0].attempts[0].architecture is None
    assert len(native_providers.clients) == len(native_providers.closed)


def test_terminal_record_failure_sets_failed_checkpoint_after_completed_searches(hotpot_settings, native_providers):
    class TerminalFailure(Callback):
        def record(self, context, report):
            if context.kind == "study":
                raise OSError("terminal artifact failure")

    configured = hotpot_settings(trials=1)
    with pytest.raises(OSError, match="terminal artifact failure"):
        invoke(configured, native_providers, callbacks=(TerminalFailure(),))
    result = StudyReport.model_validate_json((configured.output / "study.json").read_text())
    assert result.status == "failed" and result.error_type == "OSError"
    assert len(result.runs) == 3 and all(item.heldout.answer_f1 == 100 for item in result.runs)


def test_best_curve_and_heldout_use_actual_evaluated_winner(hotpot_settings, native_providers, monkeypatch):
    programs = []
    values = [10, 30, 20, 30]

    def evaluate(program, examples, **kwargs):
        position = len(programs) % 4
        if position == 3:
            assert program is programs[-2]
        programs.append(program)
        return EvaluationReport(
            examples=len(examples),
            valid_predictions=len(examples),
            **dict.fromkeys(
                ("answer_f1", "answer_em", "supporting_f1", "supporting_em", "joint_f1", "joint_em"), values[position]
            ),
        )

    monkeypatch.setattr(run, "evaluate", evaluate)
    result = invoke(hotpot_settings(trials=3), native_providers)
    assert len(programs) == 12
    for optimization in result.runs:
        assert [attempt.score for attempt in optimization.attempts] == [10, 30, 20]
        assert [attempt.incumbent for attempt in optimization.attempts] == [10, 30, 30]
        assert optimization.best_score == optimization.heldout.answer_f1 == 30
        assert optimization.best_architecture == optimization.attempts[1].architecture


def test_real_evaluate_preserves_native_adapter_parse_error_and_cleans_up(hotpot_settings, native_providers):
    events = []

    class Observe(Callback):
        def record(self, context, report):
            events.append((context.kind, getattr(report, "error_type", None)))

    class ExistingDSPyCallback(BaseCallback):
        def __init__(self):
            self.lm_starts = 0

        def on_lm_start(self, call_id, instance, inputs):
            self.lm_starts += 1

    existing = ExistingDSPyCallback()
    native_providers.task_content = '{"answer":"Malformed","supporting_facts":"not a citation list"}'
    settings = hotpot_settings(trials=1)
    with dspy.context(callbacks=[existing]), pytest.raises(AdapterParseError):
        invoke(settings, native_providers, callbacks=(Observe(),))
    report = StudyReport.model_validate_json((settings.output / "study.json").read_text())
    assert report.status == "failed" and report.error_type == "AdapterParseError"
    assert len(report.runs) == len(report.runs[0].attempts) == 1
    assert report.runs[0].error_type == "AdapterParseError"
    assert report.runs[0].attempts[0].state == "FAIL"
    assert report.runs[0].attempts[0].score is report.runs[0].heldout is None
    assert {kind for kind, _ in events} == {"trial", "optimization", "study"}
    assert existing.lm_starts >= 1
    assert len(native_providers.clients) == len(native_providers.closed)
