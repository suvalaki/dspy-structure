"""An explicit cookbook experiment, using native DSPy and Optuna throughout."""

import copy
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import dspy
import optuna

from dspy_structure import DecisionSampler, StructuralOptimizer
from dspy_structure_cookbook.common import Recipe
from dspy_structure_cookbook.reporting import (
    CompleteReport,
    DataProvenance,
    EnvironmentMetadata,
    Phase,
    ReportDraft,
    TrialRecord,
)
from dspy_structure_cookbook.run import CallCounter, CookbookScoring, evaluate, reserve_report, write_report
from dspy_structure_cookbook.settings import RecipeSettings
from dspy_structure_cookbook.strategies import NativeStrategy, SelectionStrategy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperimentData:
    """Fixed selection and held-out partitions with recipe-owned provenance."""

    selection: Sequence[dspy.Example]
    heldout: Sequence[dspy.Example]
    provenance: DataProvenance


@dataclass(frozen=True)
class LifecycleEvent:
    """Observational callback payload, with detached trial records.

    Phase events precede each named phase. Trial events follow native storage
    completion (also on failed compilation). Ordinary callback exceptions are
    logged by type and isolated; interrupts propagate. Callbacks never schedule
    trials, alter objectives or receive providers/credentials.
    """

    kind: Literal["phase", "trial", "complete", "failure"]
    phase: Phase
    recipe: str
    report_path: Path
    trial: TrialRecord | None = None
    objective: float | None = None
    error_type: str | None = None


LifecycleCallback = Callable[[LifecycleEvent], None]


class _ObservedStudy(optuna.Study):
    """Add an ordinary native optimize callback to the compiler-owned call.

    StructuralOptimizer owns its optimize invocation. This small public Study
    subclass forwards it unchanged, adding only observation/checkpoint callbacks.
    No ask/tell loop, storage internals or sampler wrapping is involved.
    """

    def __init__(self, sampler, on_trial):
        storage = optuna.storages.InMemoryStorage()
        created = optuna.create_study(direction="maximize", storage=storage, sampler=sampler)
        super().__init__(created.study_name, storage=storage, sampler=sampler)
        self.on_trial = on_trial
        self.observed: set[int] = set()

    def _observe(self, study, trial):
        if trial.number not in self.observed and trial.state.is_finished():
            self.observed.add(trial.number)
            self.on_trial(study, trial)

    def optimize(self, *args, callbacks=None, **kwargs):
        try:
            return super().optimize(*args, callbacks=[*(callbacks or ()), self._observe], **kwargs)
        finally:
            # Optuna propagates uncaught objective failures before its callback
            # loop; the trial has already been committed to native storage.
            for trial in self.get_trials(deepcopy=False):
                self._observe(self, trial)


class ExperimentDriver:
    """Configure, select, finalize, assess, verify replay, and report.

    A driver is single-use. A new driver creates a new study; it never resumes
    an old report. Settings fix data sizes, seed and objective; the strategy
    supplies the actual native sampler. The caller owns LM/context lifetime.
    Existing report paths are refused unless overwrite is explicitly enabled.
    """

    def __init__(
        self,
        recipe: Recipe,
        settings: RecipeSettings,
        *,
        lm: dspy.LM,
        counter: CallCounter,
        metadata: EnvironmentMetadata,
        strategy: SelectionStrategy | None = None,
        callbacks: Sequence[LifecycleCallback] = (),
        data: ExperimentData | None = None,
    ):
        self.recipe = recipe
        self.settings = settings.model_copy(deep=True)
        self.lm, self.counter, self.metadata = lm, counter, copy.deepcopy(metadata)
        self.strategy = strategy if strategy is not None else NativeStrategy(settings.sampler)
        self.callbacks, self.data = tuple(callbacks), data
        self.destination = settings.output / recipe.name / f"{self.strategy.name}-seed{settings.seed}.json"
        self.phase: Phase = "configure"
        self.study: optuna.Study | None = None
        self.optimizer: StructuralOptimizer | None = None
        self.winner: dspy.Module | None = None
        self._used = False
        self.report: ReportDraft = self._initial_report()

    def _initial_report(self) -> ReportDraft:
        return {
            "report_schema": 1,
            "status": "configured",
            "recipe": self.recipe.name,
            "title": self.recipe.title,
            "metric": self.recipe.metric_name,
            "dataset": None,
            "environment": self.metadata,
            "conditions": {
                "seed": self.settings.seed,
                "trials": self.settings.trials,
                "selection_size": self.settings.selection_size,
                "heldout_size": self.settings.test_size,
                "sampler": self.strategy.name,
                "tpe_startup_trials": self.strategy.startup_trials,
                "call_penalty": self.settings.call_penalty,
                "objective": "quality_percent - call_penalty * mean_logical_lm_calls",
                "enqueued_references": list(self.recipe.references),
                "heldout_policy": "No held-out evaluation until selection is complete; no test-driven reselection",
                "cache_policy": "Caller-owned native DSPy cache; CLI uses scoped memory cache unless cache_dir is explicit",
                "usage_note": "Logical calls include cache hits. Empty usage means cached or unreported; failed calls may have no usage. HTTP requests are not separately instrumented.",
            },
            "topology": copy.deepcopy(self.recipe.topology),
            "reference_params": copy.deepcopy(self.recipe.references),
            "trials": [],
        }

    def _emit(
        self,
        kind: Literal["phase", "trial", "complete", "failure"],
        *,
        trial: TrialRecord | None = None,
        error_type: str | None = None,
    ) -> None:
        event = LifecycleEvent(
            kind,
            self.phase,
            self.recipe.name,
            self.destination,
            trial=copy.deepcopy(trial),
            objective=self.report.get("best_selection_objective"),
            error_type=error_type,
        )
        for callback in self.callbacks:
            try:
                callback(copy.deepcopy(event))
            except Exception as error:
                logger.warning("Lifecycle callback failed (%s)", type(error).__name__)

    def _begin(self, phase: Phase) -> None:
        self.phase = phase
        logger.info("%s/%s: %s", self.recipe.name, self.strategy.name, phase)
        self._emit("phase")

    def _trial_record(self, trial: optuna.trial.FrozenTrial) -> TrialRecord:
        record: TrialRecord = {
            "number": trial.number,
            "state": trial.state.name,
            "params": dict(trial.params),
            "objective": trial.value,
            "metric_calls": trial.user_attrs.get("metric_calls"),
            "observations": trial.user_attrs.get("scoring_observations", {}),
        }
        if self.study is not None and isinstance(self.study.sampler, DecisionSampler):
            record["semantic_decisions"] = trial.user_attrs.get("decision_probabilities", {})
        return record

    def _on_trial(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        self.report["trials"] = [self._trial_record(item) for item in study.trials]
        write_report(self.report, self.destination)
        record = self._trial_record(trial)
        logger.info(
            "%s/%s: trial %d %s objective=%s",
            self.recipe.name,
            self.strategy.name,
            trial.number,
            trial.state.name,
            trial.value,
        )
        self._emit("trial", trial=record)

    def _configured(self) -> tuple[ExperimentData, optuna.Study, StructuralOptimizer]:
        if self.data is None or self.study is None or self.optimizer is None:
            raise RuntimeError("Configure the experiment before selection or assessment")
        return self.data, self.study, self.optimizer

    def configure(self) -> None:
        """Freeze the explicit recipe data and create the native study/optimizer."""
        self._begin("configure")
        if self.data is None:
            self.data = ExperimentData(
                *self.recipe.load_splits(
                    selection_size=self.settings.selection_size,
                    test_size=self.settings.test_size,
                    seed=self.settings.seed,
                )
            )
        if not self.data.selection or not self.data.heldout:
            raise ValueError("Selection and held-out partitions must both be nonempty")
        self.report["dataset"] = copy.deepcopy(self.data.provenance)
        self.report["conditions"].update(selection_size=len(self.data.selection), heldout_size=len(self.data.heldout))
        self.study = _ObservedStudy(self.strategy.create_sampler(self.settings.seed), self._on_trial)
        for params in self.recipe.references.values():
            self.study.enqueue_trial(params)
        self.optimizer = StructuralOptimizer(
            registry=self.recipe.registry,
            scoring=CookbookScoring(self.recipe, self.lm, self.counter, self.settings.call_penalty),
            max_full_evals=self.settings.trials,
            study=self.study,
            track_stats=isinstance(self.study.sampler, DecisionSampler),
            study_identity=f"cookbook:{self.recipe.name}:{self.metadata['model']['digest']}:{self.settings.seed}",
        )
        write_report(self.report, self.destination)

    def select(self) -> None:
        """Select structure on selection rows, within the existing metric budget."""
        data, study, optimizer = self._configured()
        self._begin("selection")
        self.report["status"] = "selection_in_progress"
        write_report(self.report, self.destination)
        started = time.perf_counter()
        try:
            self.winner = optimizer.compile(self.recipe.student, valset=data.selection, n_trials=self.settings.trials)
        finally:
            self.report["selection_seconds"] = time.perf_counter() - started
            self.report["selection_metric_calls"] = optimizer.budget.used if optimizer.budget else 0
            self.report["metric_call_limit"] = self.settings.trials * len(data.selection)
            if isinstance(study.sampler, DecisionSampler):
                self.report["decision_calls_selection"] = study.sampler.decision_calls

    def finalize(self) -> None:
        """Record the winner already chosen by the native study, before holdout."""
        _, study, _ = self._configured()
        self._begin("finalize")
        self.report.update(
            status="finalized", best_params=dict(study.best_params), best_selection_objective=study.best_value
        )
        write_report(self.report, self.destination)

    def assess(self) -> None:
        """Assess fixed references and the fixed winner on separate held-out rows."""
        data, _, optimizer = self._configured()
        if self.winner is None:
            raise RuntimeError("Select and finalize a program before held-out assessment")
        self._begin("assessment")
        self.report.update(status="heldout_in_progress", heldout_references={})
        write_report(self.report, self.destination)
        for name, params in self.recipe.references.items():
            program = optimizer.reconstruct(self.recipe.student, params=params)
            self.report["heldout_references"][name] = evaluate(
                program, data.heldout, self.recipe, self.lm, self.counter
            )
            write_report(self.report, self.destination)
        self.report["heldout_selected"] = evaluate(self.winner, data.heldout, self.recipe, self.lm, self.counter)
        self.report["heldout_metric_calls"] = (
            sum(item["metric_calls"] for item in self.report["heldout_references"].values())
            + self.report["heldout_selected"]["metric_calls"]
        )
        self.report["heldout_delta_vs_direct"] = (
            self.report["heldout_selected"]["quality_percent"]
            - self.report["heldout_references"]["direct"]["quality_percent"]
        )

    def verify_replay(self) -> None:
        """Materialize the chosen topology without scoring or selector calls."""
        _, study, optimizer = self._configured()
        self._begin("replay")
        before = self.counter.calls
        replayed = optimizer.reconstruct(self.recipe.student, params=study.best_params)
        self.report["replay_materialized_without_calls"] = replayed is not self.winner and self.counter.calls == before

        def topology(program):
            return [
                (path, type(module).__module__, type(module).__qualname__)
                for path, module in program.named_sub_modules()
            ]

        self.report["replay_topology_matches"] = topology(replayed) == topology(self.winner)
        self.report["replay_verified"] = (
            self.report["replay_materialized_without_calls"] and self.report["replay_topology_matches"]
        )
        if isinstance(study.sampler, DecisionSampler):
            self.report["decision_calls_after_assessment"] = study.sampler.decision_calls

    def run(self) -> CompleteReport:
        """Execute the visible phases once, retaining typed checkpoints on failure."""
        if self._used:
            raise RuntimeError("ExperimentDriver is single-use; create a new driver for another experiment")
        self._used = True
        with reserve_report(self.destination, self.settings.overwrite):
            try:
                self.configure()
                self.select()
                self.finalize()
                self.assess()
                self.verify_replay()
                self.phase = "complete"
                self.report["status"] = "complete"
                write_report(self.report, self.destination)
                self._emit("complete")
                logger.info(
                    "%s/%s: complete held-out delta=%+.2f points",
                    self.recipe.name,
                    self.strategy.name,
                    self.report["heldout_delta_vs_direct"],
                )
                return cast(CompleteReport, self.report)
            except BaseException as error:
                self.report.update(status="failed", failed_phase=self.phase, error_type=type(error).__name__)
                write_report(self.report, self.destination)
                logger.error(
                    "%s/%s: %s failed (%s)", self.recipe.name, self.strategy.name, self.phase, type(error).__name__
                )
                self._emit("failure", error_type=type(error).__name__)
                raise
