"""Attempt-count target attainment and independent winner assessment reports."""

import json

import pytest
from pydantic import ValidationError

from dspy_structure_cookbook_sampler_comparison import reporting
from dspy_structure_cookbook_sampler_comparison.reporting import (
    AttainmentRow,
    HeldoutReport,
    PolicySummary,
    RunReport,
    TrialTrace,
    attainment_rows,
    summarise_runs,
)


def _run(policy="random", seed=0, *, results=None, heldout=None, termination=None, target=85):
    results = [("COMPLETE", 50)] if results is None else results
    traces, completed, best, winner, first_hit = [], 0, None, None, None
    for number, (state, score) in enumerate(results):
        params = {"root": "direct", "root::direct.a:direct": f"prompt-{number}"}
        completed += state == "COMPLETE"
        if score is not None and (best is None or score > best):
            best, winner = score, params
        qualifying = score is not None and score >= target if target is not None else None
        if qualifying and first_hit is None:
            first_hit = number + 1
        traces.append(
            TrialTrace(
                policy=policy,
                seed=seed,
                order=0,
                number=number,
                state=state,
                params=params,
                score=score,
                incumbent=best,
                target_qualifying=qualifying,
                cumulative_completed_evaluations=completed,
                error_type="TimeoutError" if state == "FAIL" else None,
            )
        )
    return RunReport(
        policy=policy,
        seed=seed,
        order=0,
        target_percent=target,
        trial_limit=40,
        termination=termination or ("target" if first_hit is not None else "attempt_limit"),
        reached_target=first_hit is not None if target is not None else None,
        trials_to_target=first_hit,
        attempts=len(traces),
        completed_evaluations=completed,
        best_params=winner,
        best_score=best,
        trials=traces,
        heldout=heldout,
    )


def test_trial_count_includes_failed_and_pruned_attempts_and_preserves_heldout():
    run = _run(
        results=[("FAIL", None), ("PRUNED", None), ("COMPLETE", 90)],
        heldout=HeldoutReport(score=80),
    )
    restored = RunReport.model_validate_json(run.model_dump_json())
    assert restored == run
    assert (run.trials_to_target, run.attempts, run.completed_evaluations) == (3, 3, 1)
    assert [trial.state for trial in run.trials] == ["FAIL", "PRUNED", "COMPLETE"]
    assert run.trials[0].error_type == "TimeoutError" and run.trials[0].score is None
    assert run.heldout.score == 80 and run.best_score == 90
    assert json.loads(run.model_dump_json())["trials_to_target"] == 3


def test_targetless_reports_keep_quality_and_budget_without_claiming_failed_attainment():
    run = _run(target=None, results=[("FAIL", None), ("PRUNED", None), ("COMPLETE", 100)])
    assert run.target_percent is run.reached_target is run.trials_to_target is None
    assert all(trial.target_qualifying is None for trial in run.trials)
    assert run.best_score == 100 and run.attempts == 3 and run.completed_evaluations == 1
    assert RunReport.model_validate_json(run.model_dump_json()) == run
    summary = summarise_runs([run])[0]
    assert summary.target_percent is summary.n_hits is summary.attainment_percent is None
    assert summary.success_only_median_trials_to_target is None
    assert summary.n_best_scored == 1 and summary.mean_best_score_percent == 100
    assert attainment_rows([run]) == []
    assert PolicySummary.model_validate_json(summary.model_dump_json()) == summary


@pytest.mark.parametrize("changes", [{"reached_target": False}, {"reached_target": True}, {"termination": "target"}])
def test_targetless_runs_reject_target_claims(changes):
    with pytest.raises(ValidationError):
        RunReport(**{**_run(target=None).model_dump(), **changes})


@pytest.mark.parametrize(
    "changes", [{"n_hits": 0}, {"attainment_percent": 0}, {"success_only_median_trials_to_target": 1}]
)
def test_targetless_summaries_reject_attainment_claims(changes):
    summary = summarise_runs([_run(target=None)])[0]
    with pytest.raises(ValidationError):
        PolicySummary(**{**summary.model_dump(), **changes})


@pytest.mark.parametrize("target", [None, 90])
def test_summaries_and_curves_do_not_mix_different_target_settings(target):
    runs = [_run(), _run(seed=1, target=target)]
    for summarize in (summarise_runs, attainment_rows):
        with pytest.raises(ValueError, match="same target"):
            summarize(runs)


def test_first_qualifying_attempt_remains_the_target_when_later_trials_also_qualify():
    run = _run(results=[("COMPLETE", 50), ("COMPLETE", 85), ("COMPLETE", 95)])
    assert run.trials_to_target == 2 and run.best_score == 95
    assert run.best_params == run.trials[2].params


def test_setup_failure_has_zero_attempts_and_a_posttarget_callback_error_keeps_the_hit():
    failed = _run(results=[], termination="programmer_error")
    assert failed.trials_to_target is None and failed.attempts == failed.completed_evaluations == 0
    assert failed.best_params is failed.best_score is None
    reached = _run(results=[("COMPLETE", 90)], termination="programmer_error")
    assert reached.reached_target and reached.trials_to_target == 1


@pytest.mark.parametrize(
    "values",
    [
        {"score": -0.1},
        {"score": 100.1},
        {"score": float("nan")},
        {"score": float("inf")},
        {"error_type": ""},
        {"elapsed_seconds": 1},
    ],
)
def test_heldout_report_rejects_invalid_scores_and_removed_timing_fields(values):
    with pytest.raises(ValidationError):
        HeldoutReport(**values)


@pytest.mark.parametrize(
    "changes",
    [
        {"state": "RUNNING"},
        {"policy": ""},
        {"number": -1},
        {"number": True},
        {"score": 101},
        {"incumbent": -1},
        {"score": None},
        {"error_type": ""},
        {"state": "FAIL"},
        {"state": "FAIL", "score": None, "target_qualifying": True},
        {"cumulative_completed_evaluations": 2},
        {"cumulative_completed_evaluations": -1},
        {"completed_elapsed_seconds": 1},
        {"task_usage": {}},
    ],
)
def test_trace_requires_finished_native_states_and_scored_completion(changes):
    original = _run().trials[0].model_dump()
    with pytest.raises(ValidationError):
        TrialTrace(**{**original, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"target_percent": 0.85},
        {"trial_limit": 0},
        {"termination": "running"},
        {"reached_target": True},
        {"trials_to_target": 1},
        {"trials_to_target": 0},
        {"termination": "target"},
        {"attempts": 0},
        {"trial_limit": 1, "attempts": 2},
        {"completed_evaluations": 0},
        {"best_score": 101},
        {"best_score": None},
        {"best_params": None},
        {"best_score": 40},
        {"best_params": {"root": "unobserved"}},
        {"time_to_target_seconds": 1},
        {"wall_limit_seconds": 10},
    ],
)
def test_run_rejects_inconsistent_counts_winners_and_deleted_timing_fields(changes):
    with pytest.raises(ValidationError):
        RunReport(**{**_run().model_dump(), **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"policy": "other"},
        {"seed": 3},
        {"order": 1},
        {"number": 1},
        {"cumulative_completed_evaluations": 0},
        {"target_qualifying": True},
    ],
)
def test_run_rejects_misattributed_or_inconsistent_trial_records(changes):
    run = _run()
    trace = {**run.trials[0].model_dump(), **changes}
    with pytest.raises(ValidationError):
        RunReport(**{**run.model_dump(), "trials": [trace]})


def test_target_count_must_identify_the_first_qualifying_attempt():
    run = _run(results=[("COMPLETE", 50), ("COMPLETE", 90)])
    with pytest.raises(ValidationError, match="first qualifying"):
        RunReport(**{**run.model_dump(), "trials_to_target": 1})


def test_summary_retains_failures_and_nohits_in_the_attainment_denominator():
    first = _run(results=[("COMPLETE", 50), ("COMPLETE", 85)])
    second = _run(seed=1, results=[("FAIL", None), ("COMPLETE", 30), ("PRUNED", None), ("COMPLETE", 90)])
    failed = _run(seed=2, results=[("FAIL", None)], termination="provider_error")
    no_hit = _run(seed=3, results=[("COMPLETE", 60), ("COMPLETE", 70)])
    tpe = _run("tpe", results=[])
    random, other = summarise_runs([tpe, failed, second, no_hit, first])
    assert random.policy == "random" and other.policy == "tpe"
    assert (random.n_runs, random.n_hits, random.attainment_percent) == (4, 2, 50)
    assert random.success_only_median_trials_to_target == 3
    assert random.mean_attempts == 2.25 and random.mean_completed_evaluations == 1.5
    assert random.n_best_scored == 3 and random.mean_best_score_percent == pytest.approx((85 + 90 + 70) / 3)
    assert other.n_hits == 0 and other.success_only_median_trials_to_target is None
    assert other.n_best_scored == 0 and other.mean_best_score_percent is None
    assert PolicySummary.model_validate_json(random.model_dump_json()) == random


def test_heldout_mean_uses_only_observed_scores_and_exposes_its_denominator():
    scored = _run(heldout=HeldoutReport(score=80))
    zero = _run(seed=1, heldout=HeldoutReport(score=0))
    failed = _run(seed=2, heldout=HeldoutReport(error_type="TimeoutError"))
    absent = _run(seed=3)
    summary = summarise_runs([scored, zero, failed, absent])[0]
    assert summary.n_runs == 4 and summary.n_heldout_scored == 2
    assert summary.mean_heldout_score_percent == 40
    empty = summarise_runs([failed, absent])[0]
    assert empty.n_heldout_scored == 0 and empty.mean_heldout_score_percent is None


@pytest.mark.parametrize(
    "changes",
    [
        {"n_hits": 2},
        {"n_best_scored": 2},
        {"n_heldout_scored": 2},
        {"attainment_percent": 50},
        {"success_only_median_trials_to_target": 1},
        {"n_best_scored": 0},
        {"mean_heldout_score_percent": 30},
    ],
)
def test_summary_counts_and_conditional_means_must_be_honest(changes):
    original = summarise_runs([_run()])[0].model_dump()
    with pytest.raises(ValidationError):
        PolicySummary(**{**original, **changes})


def test_attainment_curve_uses_attempt_counts_without_fictitious_budget_hits():
    runs = [
        _run(results=[("FAIL", None), ("COMPLETE", 90)]),
        _run(seed=1, results=[("COMPLETE", 40), ("COMPLETE", 85)]),
        _run(seed=2, results=[("COMPLETE", 40)] * 4),
        _run(seed=3, results=[("FAIL", None)], termination="provider_error"),
        _run("tpe", results=[("COMPLETE", 10)] * 3),
    ]
    curve = attainment_rows(runs)
    assert [(row.policy, row.trials, row.n_runs, row.n_hits, row.attainment_percent) for row in curve] == [
        ("random", 0, 4, 0, 0),
        ("random", 2, 4, 2, 50),
        ("random", 4, 4, 2, 50),
        ("tpe", 0, 1, 0, 0),
        ("tpe", 3, 1, 0, 0),
    ]
    assert AttainmentRow.model_validate_json(curve[-1].model_dump_json()) == curve[-1]
    assert summarise_runs([]) == [] and attainment_rows([]) == []


@pytest.mark.parametrize(
    "values",
    [
        {"n_hits": 2, "attainment_percent": 100},
        {"n_hits": 0, "attainment_percent": 100},
        {"trials": 0, "n_hits": 1, "attainment_percent": 100},
    ],
)
def test_attainment_points_reject_invalid_denominators_and_pretrial_hits(values):
    with pytest.raises(ValidationError):
        AttainmentRow(**{"policy": "random", "trials": 1, "n_runs": 1, "n_hits": 0, "attainment_percent": 0, **values})


def test_zero_attempt_failure_has_only_the_origin_and_no_timing_compatibility():
    curve = attainment_rows([_run(results=[], termination="programmer_error")])
    assert len(curve) == 1 and curve[0].trials == curve[0].n_hits == 0
    assert not hasattr(reporting, "Usage") and not hasattr(reporting, "Seconds")
    assert not any(
        "seconds" in field
        for model in (TrialTrace, HeldoutReport, RunReport, PolicySummary, AttainmentRow)
        for field in model.model_fields
    )
