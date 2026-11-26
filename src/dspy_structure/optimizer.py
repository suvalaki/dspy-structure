"""Native Optuna compilation of registered DSPy implementation choices."""

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import dspy
import numpy as np
import optuna
from dspy.teleprompt import Teleprompter
from optuna.trial import TrialState

from dspy_structure.budget import BudgetExhaustedError, MetricBudget, _positive_integer
from dspy_structure.choice import ModuleChoice
from dspy_structure.discovery import discover_contracts
from dspy_structure.registry import ComponentRegistry, RegistrySnapshot
from dspy_structure.resolver import ArchitectureExpansionError, has_choices, resolve
from dspy_structure.sampler import DecisionSampler
from dspy_structure.scoring import EvaluationContext, ProgramScoring, ScoringResult, ScoringStrategy


class CompilationError(RuntimeError):
    """No complete, successfully evaluated architecture is available."""


class StructuralOptimizer(Teleprompter):
    """Select implementations with native sequential Optuna trials.

    Args:
        registry: Explicit application-owned fixed portfolio.
        metric: Native DSPy whole-program metric; supply this or ``scoring``.
        scoring: Custom strategy declaring a conservative metric-call bound.
        sampler: Native Optuna sampler, defaulting to TPE; conflicts with study.
        study: Existing single-objective maximize study, including native storage.
        auto: Full-evaluation preset: light=20, medium=50, heavy=100.
        max_full_evals: Validation-set equivalents of metric calls.
        max_metric_calls: Maximum additional metric calls in this compilation.
        num_threads: Native evaluator concurrency; architecture trials stay serial.
        seed: Default TPE seed, ignored when supplying a sampler or study.
        track_stats: Attach a small JSON summary to the winner and optimizer.
        study_identity: Optional caller revision for data, code, model and metric.
        objective_description: Text describing the maximization task to the selector.
        auto_discover: Defaults to True. Replace ordinary modules whose native
            signature, declared contract or statically proven forwarding contract
            has a registered portfolio. Unknown/unsupported composite contracts
            raise StaticInferenceError before evaluation. False resolves only
            explicit ModuleChoice placeholders without static inference.

    Attributes:
        study: Native Optuna study, created on first compile unless supplied.
        budget: Current/most recent compilation's metric-call counter, initially None.
        stats: Optional JSON-compatible summary when track_stats is True; otherwise None.

    Raises:
        TypeError: Registry, scorer or automatic-discovery flag has an invalid type.
        ValueError: Required options are missing, conflict, or violate budget/study constraints.

    Budget modes are exclusive; when all are unset, ``auto="light"`` applies.
    The default native trial cap is the metric-call limit (including failed and
    zero-call attempts), preventing infinite runs when metrics never execute.
    """

    def __init__(
        self,
        *,
        registry: ComponentRegistry,
        metric: Callable[..., float] | None = None,
        scoring: ScoringStrategy | None = None,
        sampler: optuna.samplers.BaseSampler | None = None,
        study: optuna.Study | None = None,
        auto: str | None = None,
        max_full_evals: int | None = None,
        max_metric_calls: int | None = None,
        num_threads: int | None = None,
        seed: int | None = None,
        track_stats: bool = False,
        study_identity: str | None = None,
        objective_description: str = "Maximize the whole-program validation metric.",
        auto_discover: bool = True,
    ):
        super().__init__()
        if not isinstance(auto_discover, bool):
            raise TypeError("auto_discover must be a boolean")
        self.auto_discover = auto_discover
        if not isinstance(registry, ComponentRegistry):
            raise TypeError("registry must be a ComponentRegistry")
        if (metric is None) == (scoring is None):
            raise ValueError("Supply exactly one of metric or scoring")
        if study is not None and sampler is not None:
            raise ValueError("A supplied study owns its sampler; do not supply both")
        if sum(mode is not None for mode in (auto, max_full_evals, max_metric_calls)) > 1:
            raise ValueError("Evaluation budget modes are mutually exclusive")
        if auto is not None and auto not in ("light", "medium", "heavy"):
            raise ValueError("auto must be light, medium or heavy")
        for name, value in (("max_full_evals", max_full_evals), ("max_metric_calls", max_metric_calls)):
            if value is not None:
                _positive_integer(value, name)
        if study_identity is not None and not isinstance(study_identity, str):
            raise TypeError("study_identity must be a string")
        if not isinstance(objective_description, str) or not objective_description:
            raise ValueError("objective_description must be a nonempty string")
        self.registry = registry
        self.scoring = ProgramScoring(metric, num_threads) if metric is not None else scoring
        if not callable(getattr(self.scoring, "estimate_metric_calls", None)) or not callable(
            getattr(self.scoring, "score", None)
        ):
            raise TypeError("scoring must implement estimate_metric_calls and score")
        self.sampler = sampler
        self.study = study
        self.auto = auto or ("light" if max_full_evals is None and max_metric_calls is None else None)
        self.max_full_evals = max_full_evals
        self.max_metric_calls = max_metric_calls
        self.seed = seed
        self.track_stats = track_stats
        self.study_identity = study_identity
        self.objective_description = objective_description
        self.stats: dict[str, Any] | None = None
        self.budget: MetricBudget | None = None
        self._snapshot: RegistrySnapshot | None = None
        self._compile_lock = threading.Lock()
        if study is not None:
            self._validate_study(study)

    @staticmethod
    def _validate_study(study: optuna.Study) -> None:
        if len(study.directions) != 1 or study.directions[0] != optuna.study.StudyDirection.MAXIMIZE:
            raise ValueError("Structural optimization requires a single maximize study")

    def _identity(self, student: dspy.Module, snapshot: RegistrySnapshot) -> dict[str, Any]:
        def nominal(signature):
            return f"{signature.__module__}.{signature.__qualname__}"

        def portfolio(choice):
            candidates = snapshot.find(choice.signature)
            if choice.candidates is not None:
                for component_id in choice.candidates:
                    if snapshot.get(component_id).signature is not choice.signature:
                        raise ValueError(f"Candidate {component_id!r} has an incompatible nominal signature")
                candidates = tuple(spec for spec in candidates if spec.id in choice.candidates)
            if not candidates:
                raise ValueError(f"No eligible components for {choice.signature.__name__}")
            return [spec.id for spec in candidates]

        return {
            "schema": 3,
            "auto_discover": self.auto_discover,
            "dependencies": {"dspy": dspy.__version__, "optuna": optuna.__version__, "numpy": np.__version__},
            "registry": [[spec.id, nominal(spec.signature)] for spec in snapshot.components],
            "student": f"{type(student).__module__}.{type(student).__qualname__}",
            "choices": [
                [
                    path,
                    nominal(choice.signature),
                    portfolio(choice),
                    choice.shared_key,
                ]
                for path, choice in student.named_sub_modules(type_=ModuleChoice)
            ],
            "revision": self.study_identity,
            "objective": self.objective_description,
            "scoring": f"{type(self.scoring).__module__}.{type(self.scoring).__qualname__}",
            "automatic_choices": self._automatic_identity(student, snapshot),
        }

    def _automatic_identity(self, student: dspy.Module, snapshot: RegistrySnapshot) -> list:
        if not self.auto_discover:
            return []
        contracts = discover_contracts(student, infer=True)
        return [
            [path, f"{signature.__module__}.{signature.__qualname__}", [spec.id for spec in snapshot.find(signature)]]
            for path, module in student.named_sub_modules()
            if not isinstance(module, ModuleChoice) and (signature := contracts.get(id(module))) is not None
        ]

    def _check_identity(self, student: dspy.Module, snapshot: RegistrySnapshot, *, initialize: bool = False) -> None:
        identity = self._identity(student, snapshot)
        saved = self.study.user_attrs.get("dspy_structure_identity")
        if saved is None:
            if not initialize or any(trial.state == TrialState.COMPLETE for trial in self.study.trials):
                raise ValueError("Study has no compatible structural metadata")
            self.study.set_user_attr("dspy_structure_identity", identity)
        elif saved != identity:
            raise ValueError("Study is incompatible with this registry, student, revision or dependencies")

    def compile(
        self,
        student: dspy.Module,
        *,
        trainset: Sequence[dspy.Example],
        valset: Sequence[dspy.Example] | None = None,
        n_trials: int | None = None,
        timeout: float | None = None,
    ) -> dspy.Module:
        """Evaluate complete architectures and return the native study winner.

        If valset is omitted, trainset is reused for selection. Native timeout
        applies at trial boundaries and does not cancel an active evaluation.
        Historical expenditure is retained on trials; budgets cover this call.

        Args:
            student: An ordinary native DSPy module, optionally containing explicit
                ModuleChoice placeholders. The original student is never modified.
            trainset: Examples exposed to custom scorers and used for selection
                when valset is omitted.
            valset: Fixed nonempty selection data. None reuses trainset.
            n_trials: Additional positive native attempt cap. None uses the metric
                call limit as a finite attempt cap. A no-choice student gets one trial.
            timeout: Positive finite native timeout in seconds, checked between trials.

        Returns:
            The native best completed trial's concrete DSPy module. Current-run
            winning state is retained; a historical winner is reconstructed.

        Raises:
            ValueError: Data/settings are invalid or the study is incompatible.
            TypeError: Module contracts, factories, copying or scorer results are invalid.
            RuntimeError: This optimizer or its semantic sampler is already compiling.
            CompilationError: No valid completed trial can be returned.
            StaticInferenceError: An automatic contract cannot be established
                from declarations or the supported static forwarding patterns.

        Configuration, probability and native evaluation errors propagate with
        accounting retained on the failed native trial. Expansion overflow is
        pruned and insufficient budget stops search without a partial objective.
        """
        if not self._compile_lock.acquire(blocking=False):
            raise RuntimeError("This optimizer is already compiling")
        try:
            return self._compile(student, trainset, valset, n_trials, timeout)
        finally:
            self._compile_lock.release()

    def _compile(self, student, trainset, valset, n_trials, timeout):
        snapshot = self.registry.snapshot()
        choices_present = has_choices(student, snapshot, auto_discover=self.auto_discover)
        trainset = tuple(trainset)
        valset = tuple(trainset if valset is None else valset)
        if not valset:
            raise ValueError("valset must contain at least one example")
        if n_trials is not None:
            _positive_integer(n_trials, "n_trials")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be positive and finite")
        limit = self.max_metric_calls
        if limit is None:
            full_evals = self.max_full_evals or {"light": 20, "medium": 50, "heavy": 100}[self.auto]
            limit = full_evals * len(valset)
        budget = MetricBudget(limit)
        self.budget = budget
        self.stats = None
        if self.study is None:
            sampler = self.sampler if self.sampler is not None else optuna.samplers.TPESampler(seed=self.seed)
            self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self._validate_study(self.study)
        self._check_identity(student, snapshot, initialize=True)
        self._snapshot = snapshot
        sampler = self.study.sampler
        semantic = isinstance(sampler, DecisionSampler)
        fixed_cost = len(valset) if isinstance(self.scoring, ProgramScoring) else None
        best_program = None
        best_number = None
        best_score = -math.inf

        def objective(trial):
            nonlocal best_program, best_number, best_score
            reservation = None
            try:
                if fixed_cost is not None and fixed_cost > budget.remaining:
                    self.study.stop()
                    raise optuna.TrialPruned("Metric budget cannot fund a full evaluation")
                sink = (lambda spec: sampler.register(trial.number, spec)) if semantic else None
                resolved = resolve(student, snapshot, trial, decision_sink=sink, auto_discover=self.auto_discover)
                trial.set_user_attr("structural_selections", resolved.selections)
                trial.set_user_attr("structural_occurrences", resolved.occurrences)
                context = EvaluationContext(trainset, valset, resolved.selections, resolved.occurrences)
                bound = self.scoring.estimate_metric_calls(context)
                reservation = budget.reserve(bound)
                with reservation:
                    result = self.scoring.score(resolved.program, replace(context, budget=reservation))
                    if not isinstance(result, ScoringResult):
                        raise TypeError("Scoring strategy must return ScoringResult")
                    # Nested observations can mutate after construction; validate
                    # the complete score at the native storage boundary as well.
                    result = ScoringResult(result.objective, result.observations)
                trial.set_user_attr("scoring_observations", dict(result.observations))
                if result.objective > best_score:
                    best_score, best_program, best_number = result.objective, resolved.program, trial.number
                return result.objective
            except BudgetExhaustedError:
                self.study.stop()
                raise optuna.TrialPruned("Metric budget cannot fund the declared full score")
            except ArchitectureExpansionError:
                raise optuna.TrialPruned("Architecture exceeded expansion limits")
            except Exception as error:
                trial.set_user_attr("structural_error", type(error).__name__)
                raise
            finally:
                trial.set_user_attr("metric_calls", reservation.used if reservation else 0)
                trial.set_user_attr("metric_calls_reserved", reservation.bound if reservation else 0)
                if semantic:
                    if self.track_stats:
                        trial.set_user_attr("decision_probabilities", sampler.get_diagnostics(trial.number))
                    sampler.clear_trial(trial.number)

        def stop_exhausted(study, trial):
            if budget.remaining == 0 or (fixed_cost is not None and fixed_cost > budget.remaining):
                study.stop()

        if semantic:
            sampler.bind(self.study, snapshot, self.objective_description, self.track_stats)
        try:
            historical = self.study.get_trials(states=(TrialState.COMPLETE,))
            if fixed_cost is None or fixed_cost <= budget.remaining:
                self.study.optimize(
                    objective,
                    n_trials=1 if not choices_present else (n_trials if n_trials is not None else limit),
                    timeout=timeout,
                    n_jobs=1,
                    callbacks=[stop_exhausted],
                )
            elif not historical:
                raise CompilationError("Metric budget cannot fund one complete evaluation")
        finally:
            if semantic:
                sampler.unbind()
        completed = self.study.get_trials(states=(TrialState.COMPLETE,))
        if not completed:
            raise CompilationError("No valid completed structural trial; inspect native study trials")
        winner = self.study.best_trial
        if winner.number != best_number:
            best_program = self.reconstruct(student, trial_number=winner.number)
        if self.track_stats:
            self.stats = {
                "best_trial_number": winner.number,
                "best_score": winner.value,
                "completed_trials": len(completed),
                "metric_calls": budget.used,
                "selections": dict(winner.params),
            }
            best_program.structural_stats = dict(self.stats)
        return best_program

    def reconstruct(
        self,
        student: dspy.Module,
        *,
        trial_number: int | None = None,
        params: Mapping[str, str] | None = None,
    ) -> dspy.Module:
        """Replay exactly one source via FixedTrial, without sampling or scoring.

        Args:
            student: Original ordinary or explicit-choice student, with unchanged
                contracts, factories and initial state.
            trial_number: Completed native trial number from this optimizer's
                study. Mutually exclusive with params.
            params: Exact active parameter-to-component-ID mapping. Can be used
                before compile; mutually exclusive with trial_number.

        Returns:
            A freshly resolved native module with the replayed architecture.

        Raises:
            ValueError: Neither/both sources supplied, missing/inactive/extra
                selections, unknown/incomplete trial, or incompatible study.
            KeyError: A selected component ID is not registered.
            TypeError: Contracts, student copying or factory results are invalid.
        """
        if (trial_number is None) == (params is None):
            raise ValueError("Supply exactly one of trial_number or params")
        snapshot = self.registry.snapshot()
        has_choices(student, snapshot, auto_discover=self.auto_discover)
        if self.study is not None:
            self._check_identity(student, snapshot)
        elif trial_number is not None:
            raise ValueError("No study is available for trial reconstruction")
        if trial_number is not None:
            matches = [trial for trial in self.study.trials if trial.number == trial_number]
            if not matches or matches[0].state != TrialState.COMPLETE:
                raise ValueError("trial_number must identify a completed trial")
            params = matches[0].params
        fixed_params = dict(params)
        resolved = resolve(student, snapshot, optuna.trial.FixedTrial(fixed_params), auto_discover=self.auto_discover)
        if resolved.selections != fixed_params:
            raise ValueError("Replay parameters contain extra or inactive structural choices")
        return resolved.program
