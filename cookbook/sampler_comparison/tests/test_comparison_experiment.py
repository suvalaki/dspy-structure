"""Native trial budgets, lifecycle outcomes, callbacks and model isolation."""

import inspect

import dspy
import optuna
import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from dspy.utils.callback import BaseCallback

from dspy_structure_cookbook_sampler_comparison import experiment
from dspy_structure_cookbook_sampler_comparison.callbacks import RunnerCallback


def run_one(configured, policy, provider, **kwargs):
    return experiment.run_one(
        configured, policy, 7, 0, rows(), rows("heldout"), lm_factory=provider, decision_lm_factory=provider, **kwargs
    )


@pytest.mark.parametrize("policy", ["random", "tpe", "decision"])
def test_native_trial_reaches_target_and_assesses_winner_separately(monkeypatch, policy):
    provider = NativeProviderFactory(monkeypatch)
    report = run_one(settings(), policy, provider)
    assert report.reached_target and report.trials_to_target == 1
    assert report.attempts == report.completed_evaluations == 1
    assert report.best_score == report.heldout.score == 100
    assert report.best_params == report.trials[0].params
    assert report.trials[0].state == "COMPLETE"
    assert len(provider.clients) == len(provider.closed) == (2 if policy == "decision" else 1)
    assert all(state == (False, True) for state in provider.cache_states)
    semantic = [request for request in provider.requests if request["semantic"]]
    assert bool(semantic) == (policy == "decision")
    assert all(request["url"].endswith("/v1/systemone") for request in semantic)
    assert all("heldout" not in str(context).lower() for context in provider.contexts)


@pytest.mark.parametrize(
    "status,error_type", [(503, "LMServerError"), (408, "LMTimeoutError"), (504, "LMTimeoutError")]
)
@pytest.mark.parametrize("failure_policy", ["stop_run", "continue_provider"])
def test_failed_attempts_consume_budget_and_native_timeouts_are_provider_errors(
    monkeypatch, status, error_type, failure_policy
):
    provider = NativeProviderFactory(monkeypatch, statuses=[status])
    report = run_one(settings(failure_policy=failure_policy), "random", provider)
    assert report.trials[0].state == "FAIL" and report.trials[0].error_type == error_type
    if failure_policy == "stop_run":
        assert report.termination == "provider_error" and report.attempts == 1
        assert report.trials_to_target is report.best_params is report.heldout is None
    else:
        assert report.termination == "target" and report.attempts == report.trials_to_target == 2
        assert report.completed_evaluations == 1 and report.error_type is None


def test_best_score_curve_and_first_target_use_attempted_trial_numbers(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    scores = iter([0.0, 0.5, 1.0, 1.0])
    monkeypatch.setattr(experiment, "accuracy", lambda row, prediction: next(scores))
    report = run_one(settings(trials=5), "decision", provider)
    assert report.trials_to_target == report.attempts == 3
    assert [trial.score for trial in report.trials] == [0, 50, 100]
    assert [trial.incumbent for trial in report.trials] == [0, 50, 100]
    assert report.best_params == report.trials[2].params
    assert report.heldout.score == 100
    assert any(context["history"] for context in provider.contexts)
    assert all(
        "SELECTION_PASSAGE" not in str(context) and "HELDOUT_PASSAGE" not in str(context)
        for context in provider.contexts
    )


def test_unreached_target_is_null_and_every_trial_is_evaluated(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    monkeypatch.setattr(experiment, "accuracy", lambda row, prediction: 0.0)
    report = run_one(settings(trials=4), "random", provider)
    assert report.termination == "attempt_limit" and not report.reached_target
    assert report.trials_to_target is None
    assert report.attempts == report.completed_evaluations == 4
    assert report.best_score == report.heldout.score == 0


@pytest.mark.parametrize("policy", ["random", "tpe", "decision"])
def test_targetless_search_uses_all_39_architecture_attempts_even_at_perfect_accuracy(monkeypatch, policy):
    provider = NativeProviderFactory(monkeypatch)
    report = run_one(settings(target_percent=None, trials=39, tpe_startup_trials=5), policy, provider)
    assert report.termination == ("catalog_exhausted" if policy == "decision" else "attempt_limit")
    assert report.attempts == report.completed_evaluations == 39
    assert report.target_percent is report.reached_target is report.trials_to_target is None
    assert all(trial.target_qualifying is None and trial.score == 100 for trial in report.trials)
    assert report.best_score == report.heldout.score == 100
    assert [trial.number for trial in report.trials] == list(range(39))
    if policy == "decision":
        # Completed architectures are removed only by Decision middleware.
        # The last remaining architecture needs no native probability request.
        assert len({trial.params["root"] for trial in report.trials}) == 39
        assert len(provider.contexts) == 38
        assert [
            len(request["payload"]["questions"]["selection"]["criteria"])
            for request in provider.requests
            if request["semantic"]
        ] == list(range(39, 1, -1))
        assert [len(evidence["history"]) for evidence in provider.contexts] == list(range(38))
    else:
        assert len({trial.params["root"] for trial in report.trials}) < 39


def test_targetless_provider_failures_and_pruning_still_consume_budget(monkeypatch):
    provider = NativeProviderFactory(monkeypatch, statuses=[503])
    evaluate, attempts = experiment._evaluate, 0

    def evaluate_or_prune(*args):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise optuna.TrialPruned()
        return evaluate(*args)

    monkeypatch.setattr(experiment, "_evaluate", evaluate_or_prune)
    report = run_one(settings(target_percent=None, trials=4, failure_policy="continue_provider"), "random", provider)
    assert [trial.state for trial in report.trials] == ["FAIL", "PRUNED", "COMPLETE", "COMPLETE"]
    assert report.attempts == 4 and report.completed_evaluations == 2
    assert report.reached_target is report.trials_to_target is None and report.heldout.score == 100


def test_decision_catalog_exhaustion_stops_without_an_extra_failed_attempt(monkeypatch):
    from dspy_structure_cookbook_ag_news.comparison import architecture_catalog

    provider = NativeProviderFactory(monkeypatch)
    report = run_one(settings(target_percent=None, trials=45), "decision", provider)
    assert report.termination == "catalog_exhausted" and report.trial_limit == 45
    assert report.attempts == report.completed_evaluations == 39
    assert all(trial.state == "COMPLETE" for trial in report.trials)
    catalog = architecture_catalog()
    assert {trial.params["root"] for trial in report.trials} == set(catalog)
    assert all(trial.configuration == catalog[trial.params["root"]] for trial in report.trials)
    assert report.best_configuration == catalog[report.best_params["root"]]
    assert report.heldout.score == 100


def test_optional_target_takes_precedence_when_final_architecture_also_exhausts_catalog(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    scores = iter([0.0] * 38 + [1.0, 1.0])
    monkeypatch.setattr(experiment, "accuracy", lambda example, prediction: next(scores))
    report = run_one(settings(target_percent=100, trials=45), "decision", provider)
    assert report.termination == "target" and report.attempts == report.trials_to_target == 39
    assert report.best_score == report.heldout.score == 100


def test_pruning_consumes_a_trial_without_a_completed_evaluation(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    evaluate = experiment._evaluate
    calls = 0

    def prune_first(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise optuna.TrialPruned()
        return evaluate(*args)

    monkeypatch.setattr(experiment, "_evaluate", prune_first)
    report = run_one(settings(), "random", provider)
    assert [trial.state for trial in report.trials] == ["PRUNED", "COMPLETE"]
    assert report.attempts == report.trials_to_target == 2 and report.completed_evaluations == 1


def test_native_dspy_callbacks_survive_evaluation_helper_context(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)

    class Observe(BaseCallback):
        def __init__(self):
            self.calls = 0

        def on_lm_start(self, call_id, instance, inputs):
            self.calls += 1

    observer = Observe()
    with dspy.context(callbacks=[observer]):
        run_one(settings(), "decision", provider)
        assert dspy.settings.callbacks == [observer]
    assert observer.calls == len(provider.requests)


def test_assessment_uses_the_actual_evaluated_object(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    evaluate = experiment._evaluate
    observed = []

    def observe(evaluator, program, errors):
        if observed:
            assert program is observed[0] and program.smoke_evaluated
        observed.append(program)
        result = evaluate(evaluator, program, errors)
        program.smoke_evaluated = True
        return result

    monkeypatch.setattr(experiment, "_evaluate", observe)
    run_one(settings(), "random", provider)
    assert len(observed) == 2


class Recording(RunnerCallback):
    def __init__(self):
        self.events = []

    def on_run_start(self, context):
        self.events.append("run_start")

    def on_trial_start(self, context, trial):
        self.events.append("trial_start")
        assert trial.params == {}

    def on_trial_end(self, context, study, trial, result):
        self.events.append("trial_end")
        assert study.trials[-1].state == trial.state
        result.params["root"] = "mutated-copy"

    def on_assessment_start(self, context, best_params, best_score):
        self.events.append("assessment_start")
        best_params["root"] = "mutated-copy"

    def on_assessment_end(self, context, result):
        self.events.append("assessment_end")
        result.score = 1

    def on_run_end(self, context, result):
        self.events.append("run_end")
        result.best_params = {"root": "mutated-copy"}


def test_lifecycle_order_context_and_result_snapshots_are_detached(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    callback = Recording()
    report = run_one(settings(), "decision", provider, callbacks=[callback, RunnerCallback()])
    assert callback.events == ["run_start", "trial_start", "trial_end", "assessment_start", "assessment_end", "run_end"]
    assert report.heldout.score == 100 and report.best_params["root"] != "mutated-copy"
    assert report.trials[0].params["root"] != "mutated-copy"


@pytest.mark.parametrize(
    "stage",
    ["on_run_start", "on_trial_start", "on_trial_end", "on_assessment_start", "on_assessment_end", "on_run_end"],
)
def test_callback_connection_errors_are_not_recoverable_model_outages(monkeypatch, stage):
    provider = NativeProviderFactory(monkeypatch)
    callback = RunnerCallback()
    ended, reports = [], []
    cleanup = RunnerCallback()
    cleanup.on_run_end = lambda context, report: ended.append(report)

    def fail(*args):
        raise ConnectionError("logging fixture failure")

    setattr(callback, stage, fail)
    with pytest.raises(ConnectionError, match="logging fixture"):
        run_one(
            settings(failure_policy="continue_provider"),
            "random",
            provider,
            callbacks=[callback, cleanup],
            on_report=reports.append,
        )
    assert len(ended) == len(reports) == 1
    assert reports[0].termination == "programmer_error" and reports[0].error_type == "ConnectionError"
    assert len(provider.clients) == len(provider.closed)


@pytest.mark.parametrize(
    "stage",
    ["on_run_start", "on_trial_start", "on_trial_end", "on_assessment_start", "on_assessment_end", "on_run_end"],
)
def test_callback_pruning_is_a_callback_failure_not_objective_pruning(monkeypatch, stage):
    provider = NativeProviderFactory(monkeypatch)
    callback = RunnerCallback()
    reports = []

    def fail(*args):
        raise optuna.TrialPruned("logging fixture failure")

    setattr(callback, stage, fail)
    with pytest.raises(optuna.TrialPruned, match="logging fixture"):
        run_one(settings(), "random", provider, callbacks=[callback], on_report=reports.append)
    assert len(reports) == 1
    assert reports[0].termination == "programmer_error" and reports[0].error_type == "TrialPruned"
    assert reports[0].attempts <= 1
    assert len(provider.clients) == len(provider.closed)


@pytest.mark.parametrize("phase", ["trial", "assessment"])
@pytest.mark.parametrize("source", ["callback", "program"])
def test_cleanup_callback_failure_preserves_primary_error(monkeypatch, phase, source):
    provider = NativeProviderFactory(monkeypatch)
    callback = RunnerCallback()
    reports, ended = [], []
    primary = ValueError("primary fixture failure")

    def fail(*args):
        raise primary

    def fail_cleanup(*args):
        ended.append(phase)
        raise TypeError("secondary fixture cleanup failure")

    setattr(callback, f"on_{phase}_end", fail_cleanup)
    if source == "callback":
        setattr(callback, f"on_{phase}_start", fail)
    else:
        evaluate = experiment._evaluate
        calls = 0

        def fail_program(*args):
            nonlocal calls
            calls += 1
            if calls == (1 if phase == "trial" else 2):
                raise primary
            return evaluate(*args)

        monkeypatch.setattr(experiment, "_evaluate", fail_program)
    with pytest.raises(ValueError, match="primary fixture") as caught:
        run_one(settings(), "random", provider, callbacks=[callback], on_report=reports.append)
    assert caught.value is primary and ended == [phase]
    assert reports[0].termination == "programmer_error" and reports[0].error_type == "ValueError"
    assert len(provider.clients) == len(provider.closed)


def test_terminal_logging_failure_after_provider_outage_fails_the_run(monkeypatch):
    provider = NativeProviderFactory(monkeypatch, statuses=[503])
    callback = RunnerCallback()
    reports = []

    def fail_cleanup(*args):
        raise TypeError("terminal logging fixture failure")

    callback.on_run_end = fail_cleanup
    with pytest.raises(TypeError, match="terminal logging"):
        run_one(settings(), "random", provider, callbacks=[callback], on_report=reports.append)
    assert reports[0].termination == "programmer_error" and reports[0].error_type == "TypeError"
    assert reports[0].trials[0].error_type == "LMServerError"
    assert len(provider.clients) == len(provider.closed)


@pytest.mark.parametrize("failure", [ValueError("metric failure"), KeyboardInterrupt()])
def test_programmer_errors_and_interrupts_checkpoint_and_cleanup(monkeypatch, failure):
    provider = NativeProviderFactory(monkeypatch)
    reports = []

    def fail(*args):
        raise failure

    monkeypatch.setattr(experiment, "accuracy", fail)
    with pytest.raises(type(failure)):
        run_one(settings(), "random", provider, on_report=reports.append)
    assert reports[0].error_type == type(failure).__name__
    assert reports[0].trials[0].state == "FAIL"
    assert len(provider.clients) == len(provider.closed)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1, 101])
def test_invalid_native_scores_fail_without_logging_a_winner(monkeypatch, score):
    provider = NativeProviderFactory(monkeypatch)
    monkeypatch.setattr(experiment, "_evaluate", lambda *args: score)
    reports = []
    with pytest.raises(ValueError, match="native accuracy"):
        run_one(settings(), "random", provider, on_report=reports.append)
    assert reports[0].best_score is None


@pytest.mark.parametrize("assessment_error", [ConnectionError("provider"), TypeError("programmer")])
def test_assessment_failures_are_separate_from_the_search_target(monkeypatch, assessment_error):
    provider = NativeProviderFactory(monkeypatch)
    evaluate = experiment._evaluate
    calls = 0
    reports = []

    def fail_assessment(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise assessment_error
        return evaluate(*args)

    monkeypatch.setattr(experiment, "_evaluate", fail_assessment)
    if isinstance(assessment_error, TypeError):
        with pytest.raises(TypeError):
            run_one(settings(), "random", provider, on_report=reports.append)
        report = reports[0]
    else:
        report = run_one(settings(), "random", provider)
    assert report.reached_target and report.trials_to_target == 1
    assert report.heldout.score is None and report.heldout.error_type == type(assessment_error).__name__


def test_same_task_and_decision_client_is_rejected_and_closed_once(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    client = provider(settings().task)
    reports = []
    with pytest.raises(ValueError, match="separate instances"):
        experiment.run_one(
            settings(),
            "decision",
            7,
            0,
            rows(),
            rows("heldout"),
            lm_factory=lambda *args, **kwargs: client,
            decision_lm_factory=lambda *args, **kwargs: client,
            on_report=reports.append,
        )
    assert provider.closed == [client] and reports[0].attempts == 0


@pytest.mark.parametrize("policy,selection", [("unknown", rows()), ("random", [])])
def test_invalid_run_inputs_report_no_trials(monkeypatch, policy, selection):
    provider = NativeProviderFactory(monkeypatch)
    reports = []
    with pytest.raises(ValueError):
        experiment.run_one(
            settings(), policy, 7, 0, selection, rows("heldout"), lm_factory=provider, on_report=reports.append
        )
    assert reports[0].attempts == 0 and not provider.clients


def test_no_clock_api_or_timing_helpers_remain():
    assert "clock" not in inspect.signature(experiment.run_one).parameters
    assert not hasattr(experiment, "LMTracker")
    assert not hasattr(experiment, "TimedDecisionSampler")


def test_runner_preserves_the_callers_disabled_native_cache(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    configured = settings(target_percent=None, trials=2)
    configured.task.cache = True
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    cache = dspy.cache
    report = run_one(configured, "decision", provider)
    assert report.attempts == 2 and report.completed_evaluations == 2
    assert dspy.cache is cache and not cache.enable_memory_cache and not cache.enable_disk_cache
    assert all(state == (False, False) for state in provider.cache_states)
    assert not hasattr(experiment, "_uncached")


@pytest.mark.parametrize("task_cache,decision_cache", [(False, False), (True, False), (False, True), (True, True)])
def test_runner_honours_independent_native_client_cache_flags(monkeypatch, task_cache, decision_cache):
    provider = NativeProviderFactory(monkeypatch)
    configured = settings()
    configured.task.cache, configured.decision.cache = task_cache, decision_cache
    cache = dspy.cache
    report = run_one(configured, "decision", provider)
    assert report.best_score == report.heldout.score == 100
    assert [client.cache for client in provider.clients] == [task_cache, decision_cache]
    assert dspy.cache is cache


def test_native_cache_reuses_task_responses_across_studies_without_skipping_trials(monkeypatch):
    provider = NativeProviderFactory(monkeypatch)
    configured = settings(target_percent=None, trials=3)
    configured.task.cache = True
    cache = dspy.cache
    cache.memory_cache["caller-sentinel"] = "preserved"
    evaluate, evaluations = experiment._evaluate, []

    def observe(evaluator, program, errors):
        evaluations.append(program)
        return evaluate(evaluator, program, errors)

    monkeypatch.setattr(experiment, "_evaluate", observe)
    first = run_one(configured, "decision", provider)
    first_task_calls = sum(not request["semantic"] for request in provider.requests)
    second = experiment.run_one(
        configured, "decision", 17, 0, rows(), rows("heldout"), lm_factory=provider, decision_lm_factory=provider
    )
    assert first.attempts == second.attempts == first.completed_evaluations == second.completed_evaluations == 3
    assert len(evaluations) == 8  # Six trial evaluations and two separate winner assessments.
    assert first_task_calls == 4 and sum(not request["semantic"] for request in provider.requests) == 4
    assert dspy.cache is cache and cache.memory_cache["caller-sentinel"] == "preserved"
    assert first.best_score == second.best_score == first.heldout.score == second.heldout.score == 100
    assert len({id(program) for program in [*evaluations[:3], *evaluations[4:7]]}) == 6
    # Proposal-seed changes above reused task responses. An actual task-generation
    # seed change must produce distinct native request keys and fresh responses.
    configured.task.seed += 1
    third = run_one(configured, "decision", provider)
    assert third.attempts == 3 and third.best_score == 100
    assert sum(not request["semantic"] for request in provider.requests) == 8


def test_native_cache_reuses_a_shared_step_between_distinct_trial_compositions(monkeypatch):
    from dspy_structure_cookbook_ag_news.comparison import architecture_catalog

    provider = NativeProviderFactory(monkeypatch)
    candidates = {
        identifier: params for identifier, params in architecture_catalog().items() if params["root"] == "evidence"
    }
    first_id = next(iter(candidates))
    first_configuration = candidates[first_id]
    second_id = next(
        identifier
        for identifier, params in candidates.items()
        if params["root::evidence.a:evidence"] == first_configuration["root::evidence.a:evidence"]
        and params["root::evidence.a:decision"] != first_configuration["root::evidence.a:decision"]
    )
    first, second = {"root": first_id}, {"root": second_id}
    create = optuna.create_study

    def study_with_two_choices(**kwargs):
        study = create(**kwargs)
        study.enqueue_trial(first)
        study.enqueue_trial(second)
        return study

    monkeypatch.setattr(experiment.optuna, "create_study", study_with_two_choices)
    configured = settings(target_percent=None, trials=2)
    configured.task.cache = True
    report = run_one(configured, "random", provider)
    assert [trial.params for trial in report.trials] == [first, second]
    assert report.attempts == report.completed_evaluations == 2
    # Two first-pipeline requests, one new classifier request, two heldout requests.
    assert len(provider.requests) == 5
    assert report.best_score == report.heldout.score == 100


def test_evaluation_failure_before_program_execution_is_preserved():
    def evaluator(program):
        raise RuntimeError("before module execution")

    with pytest.raises(RuntimeError, match="before module"):
        experiment._evaluate(evaluator, dspy.Module(), [])
