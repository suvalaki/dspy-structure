"""Inspectable paired campaign and atomic artifacts; execution is explicit."""

import csv
import hashlib
import io
import json
import logging
import platform
import random
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import dspy
import optuna
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import CliApp

from dspy_structure_cookbook.run import configure_logging, reserve_run, write_text_atomic
from dspy_structure_cookbook.settings import (
    DecisionLMSettings,
    LMSettings,
    build_decision_lm,
    build_lm,
    resolve_credentials,
)
from dspy_structure_cookbook_ag_news import comparison
from dspy_structure_cookbook_ag_news.data import DATASET, LABELS, load_splits
from dspy_structure_cookbook_sampler_comparison.callbacks import RunnerCallback
from dspy_structure_cookbook_sampler_comparison.context import middleware_names
from dspy_structure_cookbook_sampler_comparison.reporting import (
    AttainmentRow,
    PolicySummary,
    RunReport,
    attainment_rows,
    summarise_runs,
)
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings, EvidenceSettings, MLflowSettings

POLICIES = ("random", "tpe", "decision")
logger = logging.getLogger(__name__)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


class Block(_Record):
    seed: int
    policies: tuple[str, ...]


class ModelConditions(_Record):
    model: str
    endpoint: str
    configuration_fingerprint: str
    temperature: float | None
    max_tokens: int
    seed: int | None
    timeout: float
    retries: int
    cache: bool
    protocol: Literal["openai-chat"] = "openai-chat"


class DecisionModelConditions(_Record):
    """Native decision configuration; text-generation parameters do not apply."""

    model: str
    endpoint: str
    configuration_fingerprint: str
    timeout: float
    retries: int
    cache: bool
    protocol: Literal["systemone"] = "systemone"


class Plan(_Record):
    """Frozen configuration evidence, never proof of endpoint weight identity."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    schema_version: Literal[3] = 3
    task: ModelConditions
    decision: DecisionModelConditions
    target_percent: float | None
    trials: int
    selection_size: int
    test_size: int
    data_seed: int
    order_seed: int
    blocks: tuple[Block, ...]
    configurations: tuple[dict[str, str], ...]
    portfolio_fingerprint: str
    source_fingerprint: str
    dataset_repository: str
    dataset_revision: str
    selection_split: str
    heldout_split: str
    tpe_startup_trials: int
    tpe_multivariate: Literal[True] = True
    tpe_group: Literal[True] = True
    history: int
    middleware: tuple[str, ...]
    evidence: EvidenceSettings
    failure_policy: str
    mlflow: MLflowSettings
    trial_jobs: Literal[1] = 1
    evaluation_threads: Literal[1] = 1
    python: str
    dspy: str
    optuna: str
    notes: tuple[str, ...]


class DataIdentity(_Record):
    source: Literal["pinned_dataset", "injected"]
    selection_sha256: str
    heldout_sha256: str
    selection_ids: tuple[str, ...]
    heldout_ids: tuple[str, ...]


class CampaignReport(_Record):
    schema_version: Literal[3] = 3
    status: Literal["running", "complete", "failed"]
    plan: Plan
    data: DataIdentity | None = None
    planned_runs: int = Field(ge=0)
    observed_runs: int = Field(ge=0)
    runs: list[RunReport] = Field(default_factory=list)
    summaries: list[PolicySummary] = Field(default_factory=list)
    attainment: list[AttainmentRow] = Field(default_factory=list)
    error_type: str | None = None

    @model_validator(mode="after")
    def complete_denominator(self):
        if self.observed_runs != len(self.runs) or self.observed_runs > self.planned_runs:
            raise ValueError("observed_runs must match retained runs and not exceed planned_runs")
        if self.status == "complete" and self.observed_runs != self.planned_runs:
            raise ValueError("a complete campaign must retain every planned run")
        return self


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_plan(settings: ComparisonSettings) -> Plan:
    """Inspect a fixed plan without clients, data loading, secret lookup or calls."""
    portfolio = comparison.build_comparison()
    rng = random.Random(settings.order_seed)
    blocks = []
    for seed in settings.seeds:
        policies = list(POLICIES)
        rng.shuffle(policies)
        blocks.append(Block(seed=seed, policies=tuple(policies)))
    sources = {path.name: path.read_text(encoding="utf-8") for path in sorted(Path(__file__).parent.glob("*.py"))}
    notes = [
        "No live pilot has validated score spread, target reachability or statistical power.",
        "Dataset sizes are provisional engineering settings; any optional target must be predeclared before comparison.",
        "Task generation settings/seed and fixed data are common; sampler seeds do not fix remote LM responses.",
        "No reference winner is enqueued; duplicates are evaluated, with fresh studies and per-run model clients.",
        "The native trial budget counts attempts, not distinct configurations; it is not an exhaustive sweep.",
        "Native LM cache settings are recorded; the caller owns DSPy cache configuration and invalidation.",
        "Cache reuse does not remove native trial attempts or evaluation; shared warm caches confound elapsed-time comparisons.",
        "Provider-side caching and model weight identity remain unverified by plan inspection.",
        "Selector middleware supplies contract/objective/task/implementation context and bounded completed-trial history.",
        "Selection examples, recorded observations and class source are explicit optional evidence settings; heldout is excluded.",
        "A supplied target stops early; without a target the full attempted-trial budget applies, unless an error stops it.",
        "Trials-to-target counts every attempt from one; target claims are null and attainment omitted without a target.",
        "With a target, attainment includes all observed runs; success-only medians are labelled. No survival correction.",
        "Heldout assessment uses the actual winner after selection and cannot guide later choices.",
        "Latency is available through optional native DSPy tracing; the runner adds no timing layer.",
    ]
    if settings.trials <= settings.tpe_startup_trials:
        notes.append("This budget does not reach adaptive TPE sampling; use it only for feasibility checks.")

    def model_conditions(model: LMSettings) -> ModelConditions:
        metadata = model.public_metadata()
        return ModelConditions(
            model=model.model,
            endpoint=model.base_url,
            configuration_fingerprint=metadata["model"]["digest"],
            temperature=model.temperature,
            max_tokens=model.max_tokens,
            seed=model.seed,
            timeout=model.timeout,
            retries=model.num_retries,
            cache=model.cache,
        )

    def decision_conditions(model: DecisionLMSettings) -> DecisionModelConditions:
        return DecisionModelConditions(
            model=model.model,
            endpoint=model.base_url,
            configuration_fingerprint=model.public_metadata()["model"]["digest"],
            timeout=model.timeout,
            retries=model.num_retries,
            cache=model.cache,
        )

    return Plan(
        task=model_conditions(settings.task),
        decision=decision_conditions(settings.decision),
        target_percent=settings.target_percent,
        trials=settings.trials,
        selection_size=settings.selection_size,
        test_size=settings.test_size,
        data_seed=settings.data_seed,
        order_seed=settings.order_seed,
        blocks=tuple(blocks),
        configurations=comparison.comparison_catalog(),
        portfolio_fingerprint=portfolio.fingerprint,
        source_fingerprint=_digest(sources),
        dataset_repository=DATASET.repository,
        dataset_revision=DATASET.revision,
        selection_split=DATASET.selection_split,
        heldout_split=DATASET.test_split,
        tpe_startup_trials=settings.tpe_startup_trials,
        history=settings.history,
        middleware=middleware_names(settings),
        evidence=settings.evidence.model_copy(deep=True),
        failure_policy=settings.failure_policy,
        mlflow=settings.mlflow.model_copy(deep=True),
        python=platform.python_version(),
        dspy=dspy.__version__,
        optuna=optuna.__version__,
        notes=tuple(notes),
    )


def _data_identity(
    selection: Sequence[dspy.Example], heldout: Sequence[dspy.Example], source: Literal["pinned_dataset", "injected"]
) -> DataIdentity:
    def inputs(rows):
        result = set()
        for row in rows:
            if set(row.inputs()) != {"context", "question"} or row.answer not in LABELS:
                raise ValueError("AG News rows require context/question inputs and a separate valid gold answer")
            if any(not isinstance(row[name], str) or not row[name].strip() for name in ("context", "question")):
                raise ValueError("AG News input text must be nonempty")
            result.add(_digest([" ".join(row[name].casefold().split()) for name in ("context", "question")]))
        return result

    if inputs(selection) & inputs(heldout):
        raise ValueError("Selection and heldout inputs must be disjoint")
    return DataIdentity(
        source=source,
        selection_sha256=_digest([dict(row) for row in selection]),
        heldout_sha256=_digest([dict(row) for row in heldout]),
        selection_ids=tuple(str(getattr(row, "example_id", f"selection:{i}")) for i, row in enumerate(selection)),
        heldout_ids=tuple(str(getattr(row, "example_id", f"heldout:{i}")) for i, row in enumerate(heldout)),
    )


def _csv(records: list[dict[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    if records:
        columns = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in record.items()}
            )
    return stream.getvalue()


def write_campaign(report: CampaignReport, output: Path) -> None:
    """Atomically checkpoint typed JSON and plot-ready, explicitly nullable CSV."""
    write_text_atomic(report.model_dump_json(indent=2) + "\n", output / "campaign.json")
    groups = {
        "trials": [trial.model_dump(mode="json") for run in report.runs for trial in run.trials],
        "runs": [run.model_dump(mode="json", exclude={"trials"}) for run in report.runs],
        "summaries": [summary.model_dump(mode="json") for summary in report.summaries],
        "attainment": [row.model_dump(mode="json") for row in report.attainment],
    }
    for name, rows in groups.items():
        write_text_atomic(_csv(rows), output / (name + ".csv"))


def execute(
    settings: ComparisonSettings,
    *,
    data_loader: Callable[..., tuple[Sequence[dspy.Example], Sequence[dspy.Example], Any]] = load_splits,
    lm_factory: Callable[..., Any] = build_lm,
    decision_lm_factory: Callable[..., Any] = build_decision_lm,
    callbacks: Sequence[RunnerCallback] = (),
) -> Plan | CampaignReport:
    """Inspect by default; run only with explicit settings and caller-owned inputs."""
    settings = settings.model_copy(deep=True)
    plan = make_plan(settings)
    if not settings.run or settings.list:
        print(plan.model_dump_json(indent=2))
        return plan
    from dspy_structure_cookbook_sampler_comparison.experiment import run_one

    configure_logging(settings.log_level)
    settings = resolve_credentials(settings)
    reports: list[RunReport] = []
    data = None
    with reserve_run(settings.output, settings.overwrite):
        write_text_atomic(plan.model_dump_json(indent=2) + "\n", settings.output / "plan.json")

        def checkpoint(
            status: Literal["running", "complete", "failed"], error_type: str | None = None
        ) -> CampaignReport:
            report = CampaignReport(
                status=status,
                plan=plan,
                data=data,
                planned_runs=len(plan.blocks) * len(POLICIES),
                observed_runs=len(reports),
                runs=list(reports),
                summaries=summarise_runs(reports),
                attainment=attainment_rows(reports),
                error_type=error_type,
            )
            write_campaign(report, settings.output)
            return report

        try:
            with ExitStack() as cleanup:
                active_callbacks = tuple(callbacks)
                if settings.mlflow.enabled:
                    import mlflow
                    from mlflow.utils.autologging_utils import get_autologging_config

                    from dspy_structure_cookbook_sampler_comparison.mlflow_callback import MLflowCallback

                    cleanup.callback(mlflow.set_tracking_uri, mlflow.get_tracking_uri())
                    cleanup.callback(
                        dspy.configure,
                        callbacks=list(dspy.settings.callbacks),
                        track_usage=dspy.settings.track_usage,
                    )
                    defaults = {
                        "log_traces": True,
                        "log_traces_from_compile": False,
                        "log_traces_from_eval": True,
                        "log_compiles": False,
                        "log_evals": False,
                        "disable": True,
                        "silent": False,
                    }
                    previous = {key: get_autologging_config("dspy", key, value) for key, value in defaults.items()}
                    cleanup.callback(mlflow.dspy.autolog, **previous)
                    tracking_uri = settings.mlflow.tracking_uri or (
                        "sqlite:///" + (settings.output / "mlflow.db").resolve().as_posix()
                    )
                    mlflow.set_tracking_uri(tracking_uri)
                    experiment = mlflow.get_experiment_by_name(settings.mlflow.experiment_name)
                    experiment_id = (
                        experiment.experiment_id
                        if experiment is not None
                        else mlflow.create_experiment(
                            settings.mlflow.experiment_name,
                            artifact_location=(settings.output / "mlflow-artifacts").resolve().as_uri()
                            if settings.mlflow.tracking_uri is None
                            else None,
                        )
                    )
                    mlflow.dspy.autolog(
                        log_traces=settings.mlflow.log_traces,
                        log_traces_from_eval=settings.mlflow.log_traces,
                    )
                    if settings.mlflow.log_traces:
                        from dspy_structure_cookbook_sampler_comparison.reference_callback import (
                            ReferenceAnswerCallback,
                        )

                        dspy.configure(callbacks=[*dspy.settings.callbacks, ReferenceAnswerCallback()])
                    cleanup.callback(mlflow.flush_trace_async_logging)
                    active_callbacks = (MLflowCallback(experiment_id),) + active_callbacks
                selection, heldout, _ = data_loader(
                    selection_size=settings.selection_size, test_size=settings.test_size, seed=settings.data_seed
                )
                if len(selection) != settings.selection_size or len(heldout) != settings.test_size:
                    raise ValueError("Loaded partitions must match the declared sizes")
                data = _data_identity(
                    selection, heldout, "pinned_dataset" if data_loader is load_splits else "injected"
                )
                checkpoint("running")
                for block in plan.blocks:
                    for order, policy in enumerate(block.policies):

                        def retain(report: RunReport) -> None:
                            reports.append(report)
                            checkpoint("running")

                        run_one(
                            settings,
                            policy,
                            block.seed,
                            order,
                            selection,
                            heldout,
                            lm_factory=lm_factory,
                            decision_lm_factory=decision_lm_factory,
                            callbacks=active_callbacks,
                            on_report=retain,
                        )
                        logger.info(
                            "Completed %s seed=%d (%d/%d runs)", policy, block.seed, len(reports), len(plan.blocks) * 3
                        )
        except BaseException as error:
            checkpoint("failed", type(error).__name__)
            raise
        return checkpoint("complete")


def main(cli_args=None):
    """Use native Pydantic CLI parsing; inspection is the default."""
    return CliApp.run(ComparisonSettings, cli_args=cli_args)


def cli():
    """Avoid printing provider error details or credential-bearing exceptions."""
    try:
        main()
    except Exception as error:
        logger.error("Comparison failed (%s); inspect campaign status/error_type.", type(error).__name__)
        raise SystemExit(1) from None
