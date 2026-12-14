"""Native Optuna objectives over an explicit, pre-existing HotpotQA portfolio."""

import random
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal

import dspy
import optuna
from dspy.evaluate import EvaluationResult
from dspy.utils.callback import BaseCallback

from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ExcludeEvaluated,
    ImplementationContext,
    ObjectiveContext,
    TaskContext,
    TrialHistory,
)
from dspy_structure.ensemble import (
    BalancedPermutations,
    EnsembleDecisionSampler,
    MeanLogProbability,
    MeanProbability,
    RandomPermutations,
)
from dspy_structure_cookbook.settings import build_decision_lm
from dspy_structure_cookbook_hotpotqa.callbacks import Callback, Context, MLflowCallback
from dspy_structure_cookbook_hotpotqa.clients import build_task_lm
from dspy_structure_cookbook_hotpotqa.data import DataSplit, load_data, metric, scores
from dspy_structure_cookbook_hotpotqa.error_policy import ExampleFailure, FailedPrediction, HandledTask, ScoreFailure
from dspy_structure_cookbook_hotpotqa.portfolio import (
    PROTOCOL,
    ComparisonPortfolio,
    architecture_catalog,
    build_comparison,
    implementation_details,
)
from dspy_structure_cookbook_hotpotqa.reporting import (
    AttemptReport,
    EvaluationReport,
    OptimizationReport,
    Report,
    StudyReport,
)
from dspy_structure_cookbook_hotpotqa.settings import HotpotSettings

Policy = Literal["random", "tpe", "decision"]


def middleware(portfolio: ComparisonPortfolio, settings: HotpotSettings):
    """Full architecture mapping, component meanings and all scored history.

    Reference answers, gold supporting facts and heldout examples are absent.
    Descriptions are shared once, rather than repeated for all 192 combinations.
    """
    return (
        ArchitectureContext(portfolio.architectures),
        ExcludeEvaluated(),
        ContractContext(),
        ObjectiveContext(
            metric="answer_f1",
            scale=(0, 100),
            description="Mean official HotpotQA answer token F1 on selection questions, in percentage points.",
        ),
        TaskContext(
            {
                "task": "Answer multi-hop questions from ten supplied Wikipedia paragraphs and cite supporting sentences.",
                "task_model": settings.task.model,
                "selection_size": settings.selection_size,
                "architecture_count": 192,
                "choice_policy": "Decision excludes completed architectures; native Random/TPE may repeat.",
            }
        ),
        ImplementationContext(implementation_details()),
        TrialHistory(),
    )


def inspect(settings: HotpotSettings, *, error_policy: ScoreFailure | None = None) -> dict[str, object]:
    """Pure declaration inspection: no data, model, cache, tracking or source reads."""
    return {
        "settings": settings.public_settings(),
        "architecture_count": 192,
        "architectures": list(architecture_catalog()),
        "protocol": PROTOCOL,
        "error_policy": error_policy.describe().model_dump(mode="json") if error_policy is not None else None,
    }


@contextmanager
def _managed_stack() -> Generator[ExitStack]:
    """Close every scope/resource while preserving the original program error."""
    stack = ExitStack()
    try:
        yield stack
    except BaseException as error:
        notes = len(getattr(error, "__notes__", ()))
        try:
            stack.__exit__(type(error), error, error.__traceback__)
        except BaseException as cleanup:
            if cleanup is not error:
                error.add_note(f"Cleanup also failed: {type(cleanup).__name__}")
        if isinstance(error, optuna.TrialPruned) and len(getattr(error, "__notes__", ())) > notes:
            raise RuntimeError("Cleanup failure must not be treated as native pruning") from error
        raise
    else:
        try:
            stack.close()
        except optuna.TrialPruned as error:
            raise RuntimeError("Cleanup failure is not native pruning") from error


@contextmanager
def _scope(callbacks: Sequence[Callback], context: Context) -> Generator[None]:
    with _managed_stack() as stack:
        for callback in callbacks:
            try:
                stack.enter_context(callback.scope(context))
            except optuna.TrialPruned as error:
                raise RuntimeError("Callback scope failure is not native pruning") from error
        yield


def _record(callbacks: Sequence[Callback], context: Context, report: Report, error: BaseException | None = None):
    """Unwind every terminal observer; retain a primary application error."""
    pending = error
    for callback in reversed(callbacks):
        try:
            callback.record(context, report)
        except BaseException as failure:
            if isinstance(report, StudyReport):
                report.status, report.error_type = "failed", report.error_type or type(failure).__name__
            if isinstance(failure, optuna.TrialPruned):
                failure = RuntimeError("Callback failure must not be treated as native pruning")
            if pending is None:
                pending = failure
            else:
                pending.add_note(f"{type(callback).__name__} record failed: {type(failure).__name__}")
                if isinstance(pending, optuna.TrialPruned):
                    primary = pending
                    pending = RuntimeError("Callback failure must not be treated as native pruning")
                    pending.__cause__ = primary
    if pending is not None and (error is None or pending is not error):
        raise pending


class _EvaluationError(BaseCallback):
    """Retain the root program error when native Evaluate cancels its worker."""

    def __init__(self, program: dspy.Module):
        self.program = program
        self.error: BaseException | None = None
        self.calls: set[str] = set()

    def on_module_start(self, call_id, instance, inputs):
        if instance is self.program:
            self.calls.add(call_id)

    def on_module_end(self, call_id, outputs, exception=None):
        if call_id in self.calls:
            self.calls.remove(call_id)
            if exception is not None and self.error is None:
                self.error = exception


def evaluate(
    program: dspy.Module,
    examples: Sequence[dspy.Example],
    *,
    callbacks: Sequence[Callback] = (),
    context: Context | None = None,
    error_policy: ScoreFailure | None = None,
) -> EvaluationReport:
    """Run native evaluation once, then aggregate its existing predictions."""
    errors = _EvaluationError(program)

    def handled(error: Exception):
        if errors.error is error:
            errors.error = None

    selected = HandledTask(program, error_policy, handled) if error_policy is not None else program

    def native_metric(example, prediction):
        try:
            return metric(example, prediction)
        except Exception as error:
            errors.error = error
            raise

    def native_evaluate(selected: dspy.Module, items: Sequence[dspy.Example]) -> EvaluationResult:
        return dspy.Evaluate(
            devset=list(items),
            metric=native_metric,
            num_threads=1,
            max_errors=1,
            display_progress=False,
            display_table=False,
        )(selected)

    evaluator = native_evaluate
    if callbacks and context is None:
        raise ValueError("Evaluation callbacks require an explicit stage context")
    if context is not None:
        for callback in reversed(callbacks):
            evaluator = callback.evaluation(context, evaluator)
    # Keep native autologging and application callbacks installed. This probe
    # performs no inference and expires with this one evaluation.
    with dspy.context(callbacks=[*dspy.settings.callbacks, errors]):
        try:
            result = evaluator(selected, examples)
        except Exception:
            if errors.error is not None:
                raise errors.error from None
            raise
    values = [scores(example, prediction) for example, prediction, _ in result.results]
    failures = tuple(
        ExampleFailure(
            index=index,
            example_id=getattr(example, "example_id", None),
            exception_type=prediction.exception_type,
            message=prediction.error_message,
            score=prediction.failure_score,
        )
        for index, (example, prediction, _) in enumerate(result.results)
        if isinstance(prediction, FailedPrediction)
    )
    fields = ("answer_f1", "answer_em", "supporting_f1", "supporting_em", "joint_f1", "joint_em")
    valid = 0
    for example, prediction, _ in result.results:
        sources = dict(example.context)
        if (
            isinstance(prediction.answer, str)
            and prediction.answer.strip()
            and prediction.supporting_facts
            and all(
                title in sources and 0 <= index < len(sources[title]) for title, index in prediction.supporting_facts
            )
        ):
            valid += 1
    return EvaluationReport(
        examples=len(examples),
        valid_predictions=valid,
        objective_summary=getattr(result, "objective_summary", None),
        failed_examples=len(failures),
        failures=failures,
        **{field: 100 * sum(getattr(value, field) for value in values) / len(values) for field in fields},
    )


def _checkpoint(report: StudyReport, output: Path, error: BaseException | None = None):
    try:
        temporary = output / "study.tmp"
        temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "study.json")
    except BaseException as failure:
        if error is None:
            raise
        error.add_note(f"Checkpoint also failed: {type(failure).__name__}")
        if isinstance(error, optuna.TrialPruned):
            raise RuntimeError("Checkpoint failure must not be treated as native pruning") from error


def execute(
    settings: HotpotSettings,
    *,
    callbacks: Sequence[Callback] = (),
    data_loader: Callable[..., DataSplit] = load_data,
    lm_factory: Callable[..., dspy.LM] = build_task_lm,
    decision_lm_factory: Callable[..., dspy.LM] = build_decision_lm,
    error_policy: ScoreFailure | None = None,
) -> StudyReport | dict[str, object]:
    """Run paired searches without touching any other experiment or service.

    The caller explicitly supplies callbacks and configures native DSPy caching.
    A selected program is retained for assessment, rather than reconstructed from
    its choices. Every native attempted trial consumes budget, including failures.
    """
    if not settings.run:
        return inspect(settings, error_policy=error_policy)
    settings.output.mkdir(parents=True, exist_ok=False)
    portfolio = build_comparison()
    objective_specs = [
        callback.objective.describe()
        for callback in callbacks
        if isinstance(callback, MLflowCallback) and callback.objective is not None
    ]
    if len(objective_specs) > 1:
        raise ValueError("Only one conditional objective reporting callback may be configured")
    report = StudyReport(
        settings=settings.public_settings(),
        seeds=tuple(settings.seeds),
        trial_limit=settings.trials,
        portfolio_sha256=portfolio.fingerprint,
        error_policy=error_policy.describe() if error_policy is not None else None,
        objective_reporting=objective_specs[0] if objective_specs else None,
    )
    context = Context("study", settings.output)
    error = None
    try:
        with _scope(callbacks, context):
            try:
                for seed in settings.seeds:
                    data = data_loader(
                        settings.data_file,
                        selection_size=settings.selection_size,
                        test_size=settings.test_size,
                        seed=(settings.data_seed + seed) % 2**32,
                    )
                    report.data[seed] = data.identity
                    policies: list[Policy] = ["random", "tpe", "decision"]
                    random.Random(settings.order_seed + seed).shuffle(policies)
                    for order, policy in enumerate(policies):
                        run = OptimizationReport(seed=seed, sampler=policy, order=order)
                        report.runs.append(run)
                        run_context = Context("optimization", settings.output, seed, policy)
                        with _scope(callbacks, run_context):
                            run_error = None
                            try:
                                _run(
                                    settings,
                                    portfolio,
                                    run,
                                    data.selection,
                                    data.heldout,
                                    callbacks,
                                    report,
                                    lm_factory,
                                    decision_lm_factory,
                                    error_policy,
                                )
                            except BaseException as failure:
                                run.error_type = type(failure).__name__
                                run_error = failure
                                raise
                            finally:
                                _record(callbacks, run_context, run, run_error)
                        _checkpoint(report, settings.output)
                report.status = "completed"
            except BaseException as failure:
                report.status, report.error_type, error = "failed", type(failure).__name__, failure
                raise
            finally:
                try:
                    _record(callbacks, context, report, error)
                except BaseException as failure:
                    report.status, report.error_type = "failed", type(failure).__name__
                    raise
                finally:
                    _checkpoint(report, settings.output, error)
    except BaseException as failure:
        report.status, report.error_type = "failed", type(failure).__name__
        _checkpoint(report, settings.output, failure)
        raise
    return report


def _run(
    settings, portfolio, run, selection, heldout, callbacks, report, lm_factory, decision_lm_factory, error_policy
):
    """The native loop: choose, construct, evaluate, observe; assess the winner."""
    with _managed_stack() as clients:
        task = lm_factory(settings.task)
        clients.callback(task.close)
        if run.sampler == "random":
            sampler = optuna.samplers.RandomSampler(seed=run.seed)
        elif run.sampler == "tpe":
            sampler = optuna.samplers.TPESampler(seed=run.seed, n_startup_trials=settings.tpe_startup_trials)
        else:
            decision = decision_lm_factory(settings.decision)
            clients.callback(decision.close)
            # Shared middleware prepares one context. The native ensemble
            # predictor permutes/pools its members, then the inherited sampler
            # makes one weighted draw for this ordinary Optuna trial.
            sampler = EnsembleDecisionSampler(
                lm=decision,
                seed=run.seed,
                n=settings.ensemble.n,
                permutation=(
                    RandomPermutations(seed=settings.ensemble.permutation_seed)
                    if settings.ensemble.permutation == "random"
                    else BalancedPermutations(seed=settings.ensemble.permutation_seed)
                ),
                aggregation=(
                    MeanProbability() if settings.ensemble.aggregation == "mean_probability" else MeanLogProbability()
                ),
                middleware=middleware(portfolio, settings),
            )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        winner = None

        # Native ask/tell keeps the frozen trial state available to observers.
        # Logging failures cannot turn an already scored trial into fake pruning.
        with dspy.context(lm=task, adapter=dspy.JSONAdapter()):
            for _ in range(settings.trials):
                trial = study.ask()
                trial_context = Context("trial", settings.output, run.seed, run.sampler, trial.number)
                outcome = AttemptReport(number=trial.number, state="FAIL", incumbent=run.best_score)
                try:
                    with _scope(callbacks, trial_context):
                        failure = None
                        try:
                            program = portfolio.registry.build(portfolio.root_signature, trial)
                            outcome.architecture = trial.params["root"]
                            outcome.configuration = dict(portfolio.architectures[outcome.architecture])
                            outcome.evaluation = evaluate(
                                program,
                                selection,
                                callbacks=callbacks,
                                context=trial_context,
                                error_policy=error_policy,
                            )
                        except BaseException as error:
                            outcome.state = "PRUNED" if isinstance(error, optuna.TrialPruned) else "FAIL"
                            study.tell(trial, state=getattr(optuna.trial.TrialState, outcome.state))
                            failure = error
                            raise
                        else:
                            outcome.score, outcome.state = outcome.evaluation.answer_f1, "COMPLETE"
                            study.tell(trial, outcome.score)
                            if run.best_score is None or outcome.score > run.best_score:
                                run.best_score, run.best_architecture, winner = (
                                    outcome.score,
                                    outcome.architecture,
                                    program,
                                )
                            outcome.incumbent = run.best_score
                        finally:
                            run.attempts.append(outcome)
                            _record(callbacks, trial_context, outcome, failure)
                            _checkpoint(report, settings.output, failure)
                except optuna.TrialPruned:
                    continue
                except BaseException:
                    # A callback may fail before its scope yields. The native
                    # asked attempt still counts and must not remain RUNNING.
                    if not any(item.number == trial.number for item in run.attempts):
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                        run.attempts.append(outcome)
                    raise
                if run.sampler == "decision" and len(
                    {t.params.get("root") for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE}
                ) == len(portfolio.architectures):
                    break
            if winner is not None:
                heldout_context = Context("heldout", settings.output, run.seed, run.sampler)
                with _scope(callbacks, heldout_context):
                    run.heldout = evaluate(
                        winner, heldout, callbacks=callbacks, context=heldout_context, error_policy=error_policy
                    )
                    _record(callbacks, heldout_context, run.heldout)
