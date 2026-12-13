"""Inspectable paired campaign and atomic artifacts; execution is explicit."""

import copy
import csv
import hashlib
import io
import json
import logging
import platform
import random
from collections.abc import Callable, Mapping, Sequence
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
from dspy_structure_cookbook_sampler_comparison.callbacks import CampaignContext, RunnerCallback
from dspy_structure_cookbook_sampler_comparison.context import middleware_names
from dspy_structure_cookbook_sampler_comparison.reporting import (
    AttainmentRow,
    PolicySummary,
    RunReport,
    attainment_rows,
    summarise_runs,
)
from dspy_structure_cookbook_sampler_comparison.settings import (
    ComparisonSettings,
    EvidenceSettings,
    MLflowSettings,
    Seed,
)

POLICIES = ("random", "tpe", "decision")
logger = logging.getLogger(__name__)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


class Block(_Record):
    seed: Seed
    data_seed: Seed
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
    schema_version: Literal[5] = 5
    task: ModelConditions
    decision: DecisionModelConditions
    target_percent: float | None
    trials: int
    selection_size: int
    test_size: int
    data_seed: Seed = Field(description="Base offset; each block records its actual derived split seed")
    order_seed: int
    blocks: tuple[Block, ...]
    configurations: tuple[dict[str, str], ...]
    architectures: dict[str, dict[str, str]]
    selection_granularity: Literal["complete_architecture"] = "complete_architecture"
    decision_exclusion: Literal["completed_architectures"] = "completed_architectures"
    portfolio_fingerprint: str
    source_fingerprint: str
    dataset_repository: str
    dataset_revision: str
    selection_split: str = Field(
        description="Declared official source partition; actual per-block membership is CampaignReport.data"
    )
    heldout_split: str = Field(
        description="Declared official source partition; actual per-block membership is CampaignReport.data"
    )
    tpe_startup_trials: int
    tpe_multivariate: Literal[True] = True
    tpe_group: Literal[True] = True
    history: int | None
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

    @model_validator(mode="after")
    def seeded_blocks(self):
        if len({block.seed for block in self.blocks}) != len(self.blocks):
            raise ValueError("Plan blocks must have distinct sampler seeds")
        if any(block.data_seed != (self.data_seed + block.seed) % 2**32 for block in self.blocks):
            raise ValueError("Block data_seed must be the base offset plus sampler seed modulo2**32")
        return self


class DataIdentity(_Record):
    source: Literal["pinned_dataset", "cached_pool", "injected"]
    data_seed: Seed
    selection_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    heldout_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selection_ids: tuple[str, ...]
    heldout_ids: tuple[str, ...]

    @model_validator(mode="after")
    def disjoint_ids(self):
        if len(set(self.selection_ids)) != len(self.selection_ids) or len(set(self.heldout_ids)) != len(
            self.heldout_ids
        ):
            raise ValueError("Partition example IDs must be unique")
        if set(self.selection_ids) & set(self.heldout_ids):
            raise ValueError("Selection and heldout example IDs must be disjoint")
        return self


class CampaignReport(_Record):
    schema_version: Literal[5] = 5
    status: Literal["running", "complete", "failed"]
    plan: Plan
    data: dict[int, DataIdentity] = Field(default_factory=dict)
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
        blocks = {block.seed: block for block in self.plan.blocks}
        for seed, identity in self.data.items():
            if seed not in blocks or identity.data_seed != blocks[seed].data_seed:
                raise ValueError("Data lineage must match a planned sampler seed and its actual data seed")
            if (
                len(identity.selection_ids) != self.plan.selection_size
                or len(identity.heldout_ids) != self.plan.test_size
            ):
                raise ValueError("Data lineage counts must match the planned partition sizes")
        if any(run.seed not in self.data for run in self.runs):
            raise ValueError("Every observed run requires its seed block's data lineage")
        if self.status == "complete" and set(self.data) != set(blocks):
            raise ValueError("A complete campaign requires data lineage for every planned seed block")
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
        blocks.append(Block(seed=seed, data_seed=(settings.data_seed + seed) % 2**32, policies=tuple(policies)))
    sources = {path.name: path.read_text(encoding="utf-8") for path in sorted(Path(__file__).parent.glob("*.py"))}
    notes = [
        "No live pilot has validated score spread, target reachability or statistical power.",
        "Dataset sizes are provisional engineering settings; any optional target must be predeclared before comparison.",
        "Task generation settings/seed are fixed; each sampler-seed block shares one seed-dependent data pair.",
        "data_seed is a base offset: actual block data seed=(data_seed+sampler seed) modulo2**32.",
        "Plan split names declare official recipe sources; cached_pool roles/membership are recorded in CampaignReport.data.",
        "No reference winner is enqueued; all policies select from the same 39 complete architecture IDs.",
        "Random and TPE retain native repeat sampling; decision middleware removes completed architectures.",
        "The native trial budget counts attempts; decision search also stops when its finite catalog is exhausted.",
        "This flat architecture protocol changes the old hierarchical prior; do not pool its results with historical runs.",
        "Native LM cache settings are recorded; the caller owns DSPy cache configuration and invalidation.",
        "Cache reuse does not remove native trial attempts or evaluation; shared warm caches confound elapsed-time comparisons.",
        "Provider-side caching and model weight identity remain unverified by plan inspection.",
        "Selector middleware supplies the full architecture/component catalog, objective/task context and completed-trial history.",
        "Selection examples, recorded observations and class source are explicit optional evidence settings; heldout is excluded.",
        "A supplied target stops early; otherwise use the attempt budget, decision catalog exhaustion, or an error boundary.",
        "Trials-to-target counts every attempt from one; target claims are null and attainment omitted without a target.",
        "With a target, attainment includes all observed runs; success-only medians are labelled. No survival correction.",
        "Heldout assessment uses the actual winner after selection and cannot guide later choices.",
        "Latency is available through optional native DSPy tracing; the runner adds no timing layer.",
        "Terminal reports include local aggregate/per-seed incumbent plots; missing attempts are not fabricated.",
        "MLflow groups all records directly below one campaign study, which owns the reports and plots.",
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
        architectures=comparison.architecture_catalog(),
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
    selection: Sequence[dspy.Example],
    heldout: Sequence[dspy.Example],
    source: Literal["pinned_dataset", "cached_pool", "injected"],
    *,
    data_seed: int,
) -> DataIdentity:
    def inputs(rows):
        result = set()
        for row in rows:
            if set(row.inputs()) != {"context", "question"} or row.answer not in LABELS:
                raise ValueError("AG News rows require context/question inputs and a separate valid gold answer")
            if any(not isinstance(row[name], str) or not row[name].strip() for name in ("context", "question")):
                raise ValueError("AG News input text must be nonempty")
            result.add(_digest([" ".join(row[name].casefold().split()) for name in ("context", "question")]))
        if len(result) != len(rows):
            raise ValueError("Each partition must contain distinct normalized inputs")
        return result

    if inputs(selection) & inputs(heldout):
        raise ValueError("Selection and heldout inputs must be disjoint")
    return DataIdentity(
        source=source,
        data_seed=data_seed,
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
    """Inspect by default; run with explicit settings, inputs and artifact callbacks.

    The cookbook entrypoints explicitly supply StudyArtifactsCallback. Library
    callers choose their own callback tuple; no plots are generated implicitly.
    """
    settings = settings.model_copy(deep=True)
    plan = make_plan(settings)
    if not settings.run or settings.list:
        print(plan.model_dump_json(indent=2))
        return plan
    from dspy_structure_cookbook_sampler_comparison.experiment import run_one

    configure_logging(settings.log_level)
    settings = resolve_credentials(settings)
    reports: list[RunReport] = []
    data: dict[int, DataIdentity] = {}
    study_client = None
    study_id = None
    tracking_uri = None
    active_callbacks = tuple(callbacks)
    campaign_error: BaseException | None = None
    with reserve_run(settings.output, settings.overwrite):
        write_text_atomic(plan.model_dump_json(indent=2) + "\n", settings.output / "plan.json")

        def snapshot(status: Literal["running", "complete", "failed"], error_type: str | None = None) -> CampaignReport:
            return CampaignReport(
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

        def checkpoint(
            status: Literal["running", "complete", "failed"], error_type: str | None = None
        ) -> CampaignReport:
            report = snapshot(status, error_type)
            write_campaign(report, settings.output)
            return report

        def terminal(primary: BaseException | None = None) -> CampaignReport:
            nonlocal campaign_error
            # Exactly one terminal dispatch, while native study/caller scopes
            # remain intact. Outer logging is registered first and unwinds last.
            report = snapshot(
                "failed" if primary is not None else "complete", type(primary).__name__ if primary else None
            )
            context = CampaignContext(settings.output, settings.public_settings(), study_id, tracking_uri)

            def failure(error: BaseException) -> None:
                nonlocal primary, report
                if primary is None:
                    primary = error
                    report = report.model_copy(update={"status": "failed", "error_type": type(error).__name__})
                    try:
                        write_campaign(report, settings.output)
                    except BaseException as write_error:
                        primary.add_note(f"Failed campaign checkpoint also failed ({type(write_error).__name__}).")
                else:
                    primary.add_note(f"Campaign-end callback or checkpoint also failed ({type(error).__name__}).")

            try:
                write_campaign(report, settings.output)
            except BaseException as error:
                failure(error)
            for callback in reversed(active_callbacks):
                try:
                    callback.on_campaign_end(copy.deepcopy(context), report.model_copy(deep=True))
                except BaseException as error:
                    failure(error)
            if primary is not None:
                campaign_error = primary
                raise primary
            return report

        try:
            with ExitStack() as cleanup:
                try:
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
                        study_client = mlflow.MlflowClient(tracking_uri=tracking_uri)
                        study_record = study_client.create_run(experiment_id, run_name="study", tags={"phase": "study"})
                        study_id = study_record.info.run_id
                        try:
                            scope = mlflow.start_run(run_id=study_id, nested=True)
                        except BaseException:
                            study_client.set_terminated(study_id, status="FAILED")
                            raise
                        cleanup.enter_context(scope)
                        # Creating then activating an existing ID preserves a caller
                        # scope without making it the parent of this separate study.
                        mlflow.log_params(
                            {
                                "seeds": json.dumps([block.seed for block in plan.blocks]),
                                "trials_per_sampler_seed": plan.trials,
                                "selection_size": plan.selection_size,
                                "heldout_size": plan.test_size,
                                "source_fingerprint": plan.source_fingerprint,
                                "data_seed_base": plan.data_seed,
                                "data_seed_rule": "(data_seed_base + sampler_seed) % 2**32",
                            },
                            synchronous=True,
                        )
                        mlflow.dspy.autolog(
                            log_traces=settings.mlflow.log_traces,
                            log_traces_from_eval=settings.mlflow.log_traces and settings.mlflow.log_traces_from_eval,
                        )
                        logging_callback = MLflowCallback(experiment_id, study_id)
                        if settings.mlflow.log_traces:
                            trace_callbacks = [*dspy.settings.callbacks, logging_callback]
                            if settings.mlflow.log_traces_from_eval:
                                from dspy_structure_cookbook_sampler_comparison.reference_callback import (
                                    ReferenceAnswerCallback,
                                )

                                trace_callbacks.append(ReferenceAnswerCallback())
                            dspy.configure(callbacks=trace_callbacks)
                        cleanup.callback(mlflow.flush_trace_async_logging)
                        active_callbacks = (logging_callback,) + active_callbacks
                    for block in plan.blocks:
                        selection, heldout, provenance = data_loader(
                            selection_size=settings.selection_size, test_size=settings.test_size, seed=block.data_seed
                        )
                        if len(selection) != settings.selection_size or len(heldout) != settings.test_size:
                            raise ValueError("Loaded partitions must match the declared sizes")
                        source: Literal["pinned_dataset", "cached_pool", "injected"] = (
                            "pinned_dataset"
                            if data_loader is load_splits
                            else "cached_pool"
                            if isinstance(provenance, Mapping) and provenance.get("source") == "cached_pool"
                            else "injected"
                        )
                        identity = _data_identity(selection, heldout, source, data_seed=block.data_seed)
                        data[block.seed] = identity
                        checkpoint("running")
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
                                data_identity=identity.model_dump(
                                    mode="json", include={"data_seed", "selection_sha256", "heldout_sha256"}
                                ),
                            )
                            logger.info(
                                "Completed %s seed=%d (%d/%d runs)",
                                policy,
                                block.seed,
                                len(reports),
                                len(plan.blocks) * 3,
                            )
                except BaseException as error:
                    return terminal(error)
                else:
                    return terminal()
        except BaseException as cleanup_error:
            # ExitStack still attempts every restoration, including native run
            # exit. A cleanup failure must not replace an application/end-hook
            # failure already selected as the campaign's primary error.
            if cleanup_error is campaign_error:
                raise
            primary = campaign_error if campaign_error is not None else cleanup_error
            if campaign_error is not None:
                primary.add_note(f"Campaign cleanup also failed ({type(cleanup_error).__name__}).")
            else:
                # Cleanup can fail after terminal hooks succeeded, including
                # after the native parent already exited. Correct its status
                # and local checkpoint without invoking any end hook twice.
                try:
                    checkpoint("failed", type(primary).__name__)
                except BaseException as write_error:
                    primary.add_note(f"Failed campaign checkpoint also failed ({type(write_error).__name__}).")
            if study_client is not None and study_id is not None:
                for name, value in (("campaign_status", "failed"), ("error_type", type(primary).__name__)):
                    try:
                        study_client.set_tag(study_id, name, value)
                    except BaseException as tag_error:
                        primary.add_note(f"Failed study tags also failed ({type(tag_error).__name__}).")
                try:
                    study_client.set_terminated(study_id, status="FAILED")
                except BaseException as status_error:
                    primary.add_note(f"Failed study termination also failed ({type(status_error).__name__}).")
            if primary is cleanup_error:
                raise
            raise primary from cleanup_error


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
