"""One native Optuna search, reported in trials rather than custom clock time."""

import copy
import math
from collections.abc import Callable, Mapping, Sequence

import dspy
import optuna
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import (
    LMAuthError,
    LMBillingError,
    LMRateLimitError,
    LMServerError,
    LMTimeoutError,
    LMTransportError,
)

from dspy_structure import DecisionSampler
from dspy_structure_cookbook.reporting import JSONValue
from dspy_structure_cookbook.settings import build_decision_lm, build_lm
from dspy_structure_cookbook_ag_news.comparison import architecture_catalog, build_comparison
from dspy_structure_cookbook_ag_news.data import metric as accuracy
from dspy_structure_cookbook_sampler_comparison.callbacks import RunContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.context import SelectionObservations, make_middleware
from dspy_structure_cookbook_sampler_comparison.reporting import HeldoutReport, RunReport, TrialTrace
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings

# Malformed output/configuration errors are deliberately not recoverable outages.
PROVIDER_ERRORS = (
    LMAuthError,
    LMBillingError,
    LMRateLimitError,
    LMServerError,
    LMTimeoutError,
    LMTransportError,
    TimeoutError,
    ConnectionError,
)


class _EvaluationError(BaseCallback):
    """Recover a program error wrapped by native Evaluate(max_errors=1)."""

    def __init__(self, program):
        self.program, self.error = program, None
        self._ids: set[str] = set()

    def on_module_start(self, call_id, instance, inputs):
        if instance is self.program:
            self._ids.add(call_id)

    def on_module_end(self, call_id, outputs, exception=None):
        if call_id in self._ids and exception is not None:
            self.error = exception


def _evaluate(evaluator, program, metric_errors):
    errors = _EvaluationError(program)
    # Preserve native tracing/user callbacks instead of masking them.
    with dspy.context(callbacks=[*dspy.settings.callbacks, errors]):
        try:
            return evaluator(program).score
        except Exception:
            if errors.error is not None:
                raise errors.error from None
            if metric_errors:
                raise metric_errors[-1] from None
            raise


def run_one(
    settings: ComparisonSettings,
    policy: str,
    seed: int,
    order: int,
    selection: Sequence[dspy.Example],
    heldout: Sequence[dspy.Example],
    *,
    lm_factory=build_lm,
    decision_lm_factory=build_decision_lm,
    callbacks: Sequence[RunnerCallback] = (),
    on_report: Callable[[RunReport], None] | None = None,
    data_identity: Mapping[str, JSONValue] | None = None,
) -> RunReport:
    """Run native trials and assess the actual evaluated winner separately.

    Trials-to-target counts every attempted native trial, including failed and
    pruned attempts. A supplied target stops at the first qualifying completed
    trial. Without a target, native trials consume the full attempted-trial
    budget unless an error or complete decision-catalog coverage stops the run.
    Random/TPE repeats still count; decision middleware removes completed IDs.
    Callback errors fail the run; terminal hooks still receive its report for
    cleanup. Callback conditions/results are detached, credential-free snapshots.
    Optional data_identity supplies the block's actual split seed and content
    hashes to logging callbacks only, never to the task or decision inputs.
    """
    callbacks = tuple(callbacks)
    context = RunContext(
        policy,
        seed,
        order,
        {
            **settings.public_settings(),
            "selection_granularity": "complete_architecture",
            "architecture_count": len(architecture_catalog()),
            "choice_policy": "exclude_completed" if policy == "decision" else "native_repeat_allowed",
            **{
                key: copy.deepcopy(data_identity[key])
                for key in ("data_seed", "selection_sha256", "heldout_sha256")
                if data_identity is not None and key in data_identity
            },
        },
    )
    clients = []
    traces: list[TrialTrace] = []
    seen: set[int] = set()
    errors: dict[int, BaseException] = {}
    metric_errors: list[BaseException] = []
    study = sampler = pending = None
    best_program = best_params = best_configuration = best_score = trials_to_target = None
    heldout_report = None
    termination = "attempt_limit"
    fatal = callback_error = None
    error_type = None
    selection_observations = None

    def notify(action: Callable[[RunnerCallback, RunContext], None], *, reverse: bool = False) -> None:
        nonlocal callback_error
        for callback in reversed(callbacks) if reverse else callbacks:
            try:
                action(callback, copy.deepcopy(context))
            except BaseException as error:
                if callback_error is None:
                    callback_error = error
                # Native optimize must not treat a callback failure as a model
                # outage or an ordinary objective pruning decision.
                if isinstance(error, (*PROVIDER_ERRORS, optuna.TrialPruned)):
                    raise RuntimeError("Runner callback failed") from error
                raise

    def metric(example, prediction):
        try:
            score = accuracy(example, prediction)
            if selection_observations is not None:
                selection_observations.observe(example, prediction, float(score))
            return score
        except BaseException as error:
            metric_errors.append(error)
            raise

    def objective(trial):
        nonlocal pending, selection_observations
        try:
            notify(lambda callback, ctx: callback.on_trial_start(ctx, trial))
            program = portfolio.registry.build(portfolio.root_signature, trial)
            metric_errors.clear()
            if settings.evidence.observations or settings.evidence.error_examples:
                selection_observations = SelectionObservations(error_examples=settings.evidence.error_examples)
            score = float(_evaluate(evaluator, program, metric_errors))
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError("native accuracy must be finite and between zero and 100")
            pending = trial.number, program
            if selection_observations is not None:
                trial.set_user_attr("observations", selection_observations.result())
            return score
        except BaseException as error:
            errors[trial.number] = callback_error if callback_error is not None else error
            raise
        finally:
            if trial.params.get("root") in portfolio.architectures:
                trial.set_user_attr("configuration", dict(portfolio.architectures[trial.params["root"]]))
            # Assessment uses the same metric wrapper with collection disabled;
            # heldout answers can never enter future selector evidence.
            selection_observations = None
            if isinstance(sampler, DecisionSampler):
                trial.set_user_attr("decision_probabilities", sampler.decisions.pop(trial.number, {}))

    def completed(native_study, trial, *, recovery=False):
        nonlocal pending, best_program, best_params, best_configuration, best_score, trials_to_target, termination
        if trial.number in seen:
            return
        seen.add(trial.number)
        complete = trial.state is optuna.trial.TrialState.COMPLETE
        if complete and (best_score is None or trial.value > best_score):
            best_score, best_params = trial.value, dict(trial.params)
            best_configuration = dict(trial.user_attrs["configuration"])
            assert pending is not None and pending[0] == trial.number
            best_program = pending[1]
        pending = None
        qualifies = complete and trial.value >= settings.target_percent if settings.target_percent is not None else None
        if qualifies and trials_to_target is None:
            trials_to_target, termination = trial.number + 1, "target"
        error = errors.get(trial.number)
        trace = TrialTrace(
            policy=policy,
            seed=seed,
            order=order,
            number=trial.number,
            state=trial.state.name,
            params=dict(trial.params),
            configuration=dict(trial.user_attrs.get("configuration", {})),
            score=trial.value if complete else None,
            incumbent=best_score,
            target_qualifying=qualifies,
            cumulative_completed_evaluations=sum(item.state == "COMPLETE" for item in traces) + int(complete),
            error_type=type(error).__name__ if error is not None else None,
        )
        traces.append(trace)
        provider_stop = (
            callback_error is None and isinstance(error, PROVIDER_ERRORS) and settings.failure_policy == "stop_run"
        )
        if provider_stop:
            termination = "provider_error"
        catalog_exhausted = (
            isinstance(sampler, DecisionSampler)
            and complete
            and set(portfolio.architectures)
            <= {item.params.get("root") for item in native_study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))}
        )
        if catalog_exhausted and not qualifies:
            termination = "catalog_exhausted"
        if not recovery and (qualifies or provider_stop or catalog_exhausted):
            native_study.stop()
        notify(
            lambda callback, ctx: callback.on_trial_end(ctx, native_study, trial, trace.model_copy(deep=True)),
            reverse=True,
        )

    try:
        with dspy.context(adapter=dspy.JSONAdapter(), disable_history=False):
            notify(lambda callback, ctx: callback.on_run_start(ctx))
            if not selection or not heldout:
                raise ValueError("selection and held-out partitions must both be nonempty")
            if policy not in ("random", "tpe", "decision"):
                raise ValueError("unknown comparison policy")
            task = lm_factory(settings.task, callbacks=[])
            clients.append(task)
            portfolio = build_comparison()
            if policy == "decision":
                decision = decision_lm_factory(settings.decision, callbacks=[])
                if decision is task:
                    raise ValueError("task and decision clients must be separate instances")
                clients.append(decision)
                sampler = DecisionSampler(
                    lm=decision, seed=seed, middleware=make_middleware(settings, portfolio, selection)
                )
            elif policy == "tpe":
                sampler = optuna.samplers.TPESampler(
                    seed=seed, multivariate=True, group=True, n_startup_trials=settings.tpe_startup_trials
                )
            else:
                sampler = optuna.samplers.RandomSampler(seed=seed)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            evaluator = dspy.Evaluate(
                devset=list(selection),
                metric=metric,
                num_threads=1,
                max_errors=1,
                display_progress=False,
                display_table=False,
                provide_traceback=False,
            )
            heldout_evaluator = dspy.Evaluate(
                devset=list(heldout),
                metric=metric,
                num_threads=1,
                max_errors=1,
                display_progress=False,
                display_table=False,
                provide_traceback=False,
            )
            with dspy.context(lm=task):
                try:
                    study.optimize(objective, n_trials=settings.trials, callbacks=[completed], catch=PROVIDER_ERRORS)
                except BaseException as error:
                    fatal = callback_error if callback_error is not None else error
                    termination, error_type = "programmer_error", type(fatal).__name__
                    for trial in study.trials:
                        if trial.state.is_finished() and trial.number not in seen:
                            completed(study, trial, recovery=True)
            if termination == "provider_error":
                error_type = next(item.error_type for item in reversed(traces) if item.error_type)
            if best_program is not None and fatal is None:
                heldout_error = None
                score = None
                try:
                    assert best_params is not None and best_score is not None
                    selected_params, selected_score = dict(best_params), float(best_score)
                    notify(
                        lambda callback, ctx: callback.on_assessment_start(ctx, dict(selected_params), selected_score)
                    )
                    with dspy.context(lm=task):
                        metric_errors.clear()
                        score = float(_evaluate(heldout_evaluator, best_program, metric_errors))
                except BaseException as error:
                    failure = callback_error if callback_error is not None else error
                    heldout_error = type(failure).__name__
                    if callback_error is not None or not isinstance(failure, PROVIDER_ERRORS):
                        fatal, error_type, termination = failure, heldout_error, "programmer_error"
                heldout_report = HeldoutReport(score=score, error_type=heldout_error)
                notify(
                    lambda callback, ctx: callback.on_assessment_end(ctx, heldout_report.model_copy(deep=True)),
                    reverse=True,
                )
    except BaseException as error:
        # Cleanup failures must not replace a primary program/callback error.
        # A logging failure after a recoverable provider outage still fails.
        if fatal is None or (isinstance(fatal, PROVIDER_ERRORS) and callback_error is not None):
            fatal = callback_error if callback_error is not None else error
        error_type = type(fatal).__name__
        termination = (
            "provider_error" if callback_error is None and isinstance(fatal, PROVIDER_ERRORS) else "programmer_error"
        )
    finally:
        for client in reversed(clients):
            try:
                client.close()
            except BaseException as error:
                if fatal is None:
                    fatal, error_type, termination = error, type(error).__name__, "programmer_error"
    report = RunReport(
        policy=policy,
        seed=seed,
        order=order,
        target_percent=settings.target_percent,
        trial_limit=settings.trials,
        termination=termination,
        reached_target=trials_to_target is not None if settings.target_percent is not None else None,
        trials_to_target=trials_to_target,
        attempts=len(traces),
        completed_evaluations=sum(item.state == "COMPLETE" for item in traces),
        best_params=best_params,
        best_configuration=best_configuration,
        best_score=best_score,
        trials=traces,
        heldout=heldout_report,
        error_type=error_type,
    )
    for callback in reversed(callbacks):
        try:
            callback.on_run_end(copy.deepcopy(context), report.model_copy(deep=True))
        except BaseException as error:
            if fatal is None or (callback_error is None and isinstance(fatal, PROVIDER_ERRORS)):
                fatal = callback_error = error
                error_type, termination = type(error).__name__, "programmer_error"
                report = report.model_copy(update={"termination": termination, "error_type": error_type})
    if on_report is not None:
        on_report(report)
    if fatal is not None and (
        callback_error is not None or not isinstance(fatal, PROVIDER_ERRORS) or termination == "programmer_error"
    ):
        raise fatal
    return report
