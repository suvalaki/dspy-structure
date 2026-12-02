"""Compare context-conditioned DecisionSampler with native Random/TPE on BoolQ."""

import csv
import hashlib
import importlib.metadata
import io
import json
import logging
import platform
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import dspy
import optuna
from pydantic_settings import CliApp

from dspy_structure import DecisionSampler
from dspy_structure.decision import (
    ContractContext,
    DecisionCall,
    DecisionContext,
    ObjectiveContext,
    TrialHistory,
    TrialObservations,
)
from dspy_structure_cookbook.driver import ExperimentData, ExperimentDriver, LifecycleCallback
from dspy_structure_cookbook.reporting import CompleteReport, ContextRecord, ReportDraft, SelectorUsage, Usage
from dspy_structure_cookbook.run import (
    CallCounter,
    configure_logging,
    native_cache,
    reserve_run,
    usage_since,
    write_report,
    write_text_atomic,
)
from dspy_structure_cookbook.settings import build_decision_lm, build_lm, resolve_credentials
from dspy_structure_cookbook.strategies import SamplerStrategy
from dspy_structure_cookbook_boolq import build
from dspy_structure_cookbook_decision.context import TaskContext
from dspy_structure_cookbook_decision.provider import (
    HF_REPOSITORY,
    HF_REVISION,
    verify_task_model,
)
from dspy_structure_cookbook_decision.reporting import (
    ComparisonRow,
    DecisionEnvironmentReport,
)
from dspy_structure_cookbook_decision.settings import POLICIES as POLICIES
from dspy_structure_cookbook_decision.settings import DecisionSettings


class CaptureContext:
    """Observe the final public selection context without changing its contract.

    This records JSON for the cookbook evidence, without providers, factories or
    hidden evaluations. The sampler still owns every actual selection.
    """

    def __init__(self):
        self.records: list[ContextRecord] = []

    def __call__(self, call: DecisionCall, context: DecisionContext) -> DecisionCall:
        self.records.append({"trial": call.evidence.trial_number, "context": call.evidence.model_dump(mode="json")})
        return call


def _source_digest(module: str) -> str:
    source = import_module(module).__file__
    if source is None:
        raise ValueError(f"Source provenance requires a file-backed module: {module}")
    return hashlib.sha256(Path(source).read_text(encoding="utf-8").encode()).hexdigest()


def make_sampler(policy, *, selector, selection, provenance, task_model, call_penalty, seed, capture):
    """Use the same portfolio/objective with native or context-conditioned search."""
    if policy == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if policy == "tpe":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=2)
    if policy not in ("decision", "decision-no-history"):
        raise ValueError("Unknown cookbook search policy")
    task_context = TaskContext(selection, provenance, task_model=task_model, call_penalty=call_penalty)

    return DecisionSampler(
        lm=selector,
        middleware=(
            ContractContext(),
            ObjectiveContext(
                metric="quality_percent - call_penalty * mean_logical_lm_calls",
                description="BoolQ accuracy percentage minus the explicitly configured logical-call penalty.",
            ),
            TrialHistory(recent=4 if policy == "decision" else 0),
            TrialObservations(keys=("quality_percent", "mean_logical_lm_calls", "prediction_failures")),
            task_context,
            capture,
        ),
        seed=seed,
        max_context_chars=24000,
    )


def comparison(reports: Sequence[CompleteReport], destination: Path) -> list[ComparisonRow]:
    """Write measured quality and separate task/selector costs for each policy."""
    if not reports:
        raise ValueError("At least one completed decision experiment is required")
    rows: list[ComparisonRow] = []
    for report in reports:
        if report["status"] != "complete":
            raise ValueError("Cannot summarize an incomplete decision experiment")
        selected = report["heldout_selected"]
        rows.append(
            {
                "Policy": report["conditions"]["sampler"],
                "Direct %": report["heldout_references"]["direct"]["quality_percent"],
                "Selected %": selected["quality_percent"],
                "Delta points": report["heldout_delta_vs_direct"],
                "Root": report["best_params"]["root"],
                "Task calls/example": selected["mean_logical_lm_calls"],
                "Decision invocations": report["selector"]["decision_invocations"],
                "Decision LM starts": report["selector"]["logical_lm_calls"],
                "Decision prompt tokens": report["selector"]["prompt_tokens_reported"],
                "Decision completion tokens": report["selector"]["completion_tokens_reported"],
                "Estimated selector USD": report["selector"]["estimated_cost_usd"],
            }
        )
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(handle.getvalue(), destination / "comparison.csv")
    return rows


def selector_usage(
    selector: dspy.LM | None,
    counter: CallCounter,
    before: tuple[int, int, int],
    sampler: optuna.samplers.BaseSampler,
    model: str,
) -> SelectorUsage:
    """Keep selector work separate, including work spent on a failed study."""
    used: Usage = (
        usage_since(selector, counter, before)
        if selector
        else {
            "logical_lm_calls": 0,
            "failed_logical_lm_calls": 0,
            "successful_calls_with_usage": 0,
            "cache_or_unreported_usage_calls": 0,
            "prompt_tokens_reported": 0,
            "completion_tokens_reported": 0,
        }
    )
    return {
        **used,
        "decision_invocations": sampler.decision_calls if isinstance(sampler, DecisionSampler) else 0,
        "model": model if isinstance(sampler, DecisionSampler) else None,
        "cache": False,
        "estimated_cost_usd": None if isinstance(sampler, DecisionSampler) else 0,
        "cost_note": "Monetary cost is unknown; no model pricing request is performed."
        if isinstance(sampler, DecisionSampler)
        else "No decision model calls.",
    }


def execute(settings: DecisionSettings, *, callbacks: Sequence[LifecycleCallback] = ()) -> list[CompleteReport] | None:
    """Run an explicit policy comparison; inspection does not resolve secrets.

    The same native BoolQ portfolio, references and selection/held-out protocol
    are used for every policy. Repeating a run requires a new output directory
    or explicit overwrite, and restores caller-owned DSPy runtime settings.
    """
    if settings.list:
        print("boolq")
        return
    if not settings.run:
        print(
            json.dumps(
                {
                    "task": "BoolQ",
                    "task_model": settings.task.model,
                    "decision_model": settings.decision.model,
                    "policies": settings.policies,
                    "settings": settings.model_dump(mode="json"),
                    "live_opt_in": "Add --run; use --use-env or --env-file explicitly to load credentials/settings",
                },
                indent=2,
            )
        )
        return
    configure_logging(settings.log_level)
    semantic = any(policy.startswith("decision") for policy in settings.policies)
    # In a native-only comparison the unused selector's secret is never read.
    active_settings = (
        settings
        if semantic
        else settings.model_copy(update={"decision": settings.decision.model_copy(update={"api_key_env": None})})
    )
    with reserve_run(settings.output, settings.overwrite), native_cache(settings.cache_dir):
        settings = resolve_credentials(active_settings)
        recipe = build()
        metadata = settings.task.public_metadata()
        metadata.update(python=platform.python_version(), dspy=dspy.__version__, optuna=optuna.__version__)
        safe_model = {
            "model": settings.task.model,
            "configuration_sha256": metadata["model"]["digest"],
            "provider": "OpenAI API compatible; configuration identity only",
        }
        if settings.verify_pinned_ollama:
            origin = settings.task.base_url.rstrip("/").removesuffix("/v1")
            metadata["huggingface_model_sha256"] = verify_task_model(origin)
            metadata.update(huggingface_repository=HF_REPOSITORY, huggingface_revision=HF_REVISION)
            metadata["identity_note"] = (
                "Explicit Ollama check verified the pinned Hugging Face GGUF SHA256; model.digest fingerprints configuration"
            )
            safe_model.update(
                huggingface_repository=HF_REPOSITORY,
                huggingface_revision=HF_REVISION,
                weights_sha256=metadata["huggingface_model_sha256"],
                provider="OpenAI API compatible; explicitly verified pinned Ollama weights",
            )
        selection, heldout, provenance = recipe.load_splits(
            selection_size=settings.selection_size, test_size=settings.test_size, seed=settings.seed
        )
        data = ExperimentData(selection, heldout, provenance)
        environment_report: DecisionEnvironmentReport = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "task": metadata,
            "decision": settings.decision.public_metadata() if semantic else None,
            "settings": settings.model_dump(mode="json"),
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("dspy", "optuna", "pydantic", "pydantic-settings", "datasets")
            },
            "source_sha256_lf": {
                path.name: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
                for path in sorted(Path(__file__).parent.glob("*.py"))
            },
            "dependency_source_sha256_lf": {
                module: _source_digest(module)
                for module in (
                    "dspy_structure_cookbook.run",
                    "dspy_structure_cookbook.settings",
                    "dspy_structure_cookbook.data",
                    "dspy_structure_cookbook_boolq.recipe",
                    "dspy_structure_cookbook_boolq.data",
                )
            },
        }
        write_report(environment_report, settings.output / "environment.json")
        task_counter, selector_counter = CallCounter(), CallCounter()
        task_lm = build_lm(settings.task, callbacks=[task_counter])
        selector = None
        reports: list[CompleteReport] = []
        logger = logging.getLogger("dspy.evaluate.evaluate")
        previous_level = logger.level
        logger.setLevel(logging.WARNING)
        try:
            selector = build_decision_lm(settings.decision, callbacks=[selector_counter]) if semantic else None
            with dspy.context(lm=task_lm, adapter=dspy.JSONAdapter(), max_history_size=100000):
                for policy in settings.policies:
                    capture = CaptureContext()
                    sampler = make_sampler(
                        policy,
                        selector=selector,
                        selection=selection,
                        provenance=provenance,
                        task_model=safe_model,
                        call_penalty=settings.call_penalty,
                        seed=settings.seed,
                        capture=capture,
                    )
                    before = selector_counter.calls, selector_counter.failures, len(selector.history) if selector else 0
                    driver = ExperimentDriver(
                        recipe,
                        settings.model_copy(update={"output": settings.output / policy}),
                        lm=task_lm,
                        counter=task_counter,
                        metadata=metadata,
                        strategy=SamplerStrategy(policy, sampler, startup_trials=2 if policy == "tpe" else None),
                        data=data,
                        callbacks=callbacks,
                    )
                    try:
                        report = driver.run()
                    finally:
                        current: ReportDraft = driver.report
                        if current["status"] in ("complete", "failed"):
                            current["selector"] = selector_usage(
                                selector, selector_counter, before, sampler, settings.decision.model
                            )
                            current["context_records"] = capture.records
                            current["context_ablation"] = (
                                "No previous-trial history"
                                if policy == "decision-no-history"
                                else "Bounded completed-trial history"
                                if policy == "decision"
                                else "No decision model"
                            )
                            write_report(current, driver.destination)
                    reports.append(report)
                    comparison(reports, settings.output)
        finally:
            logger.setLevel(previous_level)
            task_lm.close()
            if selector is not None:
                selector.close()
        return reports


def main(cli_args=None):
    """Use Pydantic's native CLI application parser and validated settings."""
    return CliApp.run(DecisionSettings, cli_args=cli_args)


def cli():
    """Keep unexpected provider error details out of terminal credential logs."""
    try:
        main()
    except Exception as error:
        logging.getLogger(__name__).error(
            "Experiment failed (%s); inspect the checkpoint's status and error_type.", type(error).__name__
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli()
