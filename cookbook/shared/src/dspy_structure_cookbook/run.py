"""Shared native evaluation, explicit CLI setup and report utilities."""

import json
import logging
import os
import platform
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import dspy
import optuna
from dspy.utils.callback import BaseCallback
from pydantic import Field
from pydantic_settings import CliApp

from dspy_structure import ScoringResult
from dspy_structure.scoring import EvaluationContext
from dspy_structure_cookbook.catalog import TASK_NAMES, build_recipe
from dspy_structure_cookbook.common import Recipe
from dspy_structure_cookbook.data import load_splits
from dspy_structure_cookbook.reporting import Assessment, CompleteReport, PredictionRecord, Usage
from dspy_structure_cookbook.settings import RecipeSettings, build_lm, resolve_credentials

logger = logging.getLogger(__name__)
TASKS = TASK_NAMES  # Compatibility list of explicit recipe names; no dataset definitions.


class CallCounter(BaseCallback):
    """Count native logical LM attempts, including cache hits and failed calls."""

    def __init__(self, report_every: int = 0):
        self.calls = 0
        self.failures = 0
        self.report_every = report_every
        self._lock = threading.Lock()

    def on_lm_start(self, call_id, instance, inputs):
        with self._lock:
            self.calls += 1
            if self.report_every and self.calls % self.report_every == 0:
                logger.info("Task LM logical calls: %d", self.calls)

    def on_lm_end(self, call_id: str, outputs: dict[str, Any] | None, exception: BaseException | None = None):
        if exception is not None:
            with self._lock:
                self.failures += 1


def usage_since(lm: dspy.LM, counter: CallCounter, before: tuple[int, int, int]) -> Usage:
    """Summarize native history without retaining prompts or provider responses."""
    calls, failures, history_start = before
    records = lm.history[history_start:]
    usages = [entry.get("usage") or {} for entry in records]
    return {
        "logical_lm_calls": counter.calls - calls,
        "failed_logical_lm_calls": counter.failures - failures,
        "successful_calls_with_usage": sum(bool(item) for item in usages),
        "cache_or_unreported_usage_calls": sum(not item for item in usages),
        "prompt_tokens_reported": sum(item.get("prompt_tokens", item.get("input_tokens", 0)) for item in usages),
        "completion_tokens_reported": sum(
            item.get("completion_tokens", item.get("output_tokens", 0)) for item in usages
        ),
    }


def evaluate(
    program: dspy.Module,
    examples: Sequence[dspy.Example],
    recipe: Recipe,
    lm: dspy.LM,
    counter: CallCounter,
    metric: Callable[..., float] | None = None,
) -> Assessment:
    """Measure a fixed program with native Evaluate and retain per-row outcomes."""
    before = counter.calls, counter.failures, len(lm.history)
    started = time.perf_counter()
    metric_calls = 0

    def counted_metric(example, prediction):
        nonlocal metric_calls
        metric_calls += 1
        return (metric or recipe.metric)(example, prediction)

    evaluation = dspy.Evaluate(
        devset=list(examples),
        metric=counted_metric,
        num_threads=1,
        display_progress=False,
        display_table=False,
        max_errors=len(examples) + 1,
        failure_score=0,
    )(program)
    usage = usage_since(lm, counter, before)
    rows: list[PredictionRecord] = []
    for example, prediction, score in evaluation.results:
        answer = getattr(prediction, "answer", None)
        answer = answer if isinstance(answer, str) else None
        row: PredictionRecord = {"example_id": example.example_id, "prediction": answer, "score": float(score)}
        if answer is None:
            row["error"] = "No parsed answer; native evaluation assigned failure_score=0"
        for metric_name, extra_metric in getattr(recipe, "extra_metrics", {}).items():
            value = 0.0 if answer is None else extra_metric(example, prediction)
            if metric_name == "exact_match":
                row["exact_match"] = value
            else:
                row.setdefault("additional_metrics", {})[metric_name] = value
        rows.append(row)
    measured: Assessment = {
        **usage,
        "quality_percent": evaluation.score,
        "elapsed_seconds": time.perf_counter() - started,
        "metric_calls": metric_calls,
        "mean_logical_lm_calls": usage["logical_lm_calls"] / len(examples),
        "prediction_failures": sum(row["prediction"] is None for row in rows),
        "rows": rows,
    }
    for metric_name in getattr(recipe, "extra_metrics", {}):
        if metric_name == "exact_match":
            measured["exact_match_percent"] = 100 * sum(row["exact_match"] for row in rows) / len(rows)
        else:
            measured.setdefault("additional_metric_percents", {})[metric_name] = (
                100 * sum(row["additional_metrics"][metric_name] for row in rows) / len(rows)
            )
    return measured


class CookbookScoring:
    """Whole-program accuracy/F1 with an optional logical-call penalty."""

    def __init__(self, recipe: Recipe, lm: dspy.LM, counter: CallCounter, call_penalty: float):
        self.recipe, self.lm, self.counter = recipe, lm, counter
        self.call_penalty = call_penalty

    def estimate_metric_calls(self, context: EvaluationContext) -> int:
        return len(context.valset)

    def score(self, program: dspy.Module, context: EvaluationContext) -> ScoringResult:
        if context.budget is None:
            raise ValueError("Scoring requires the native optimizer's metric reservation")
        measured = evaluate(
            program, context.valset, self.recipe, self.lm, self.counter, context.budget.wrap(self.recipe.metric)
        )
        objective = measured["quality_percent"] - self.call_penalty * measured["mean_logical_lm_calls"]
        return ScoringResult(objective, measured)


def write_report(report: Mapping[str, object], destination: Path) -> None:
    """Replace a complete report atomically without truncating its predecessor."""
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    write_text_atomic(content, destination)


def write_text_atomic(content: str, destination: Path) -> None:
    """Replace a complete text artifact atomically, preserving exact newlines."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix="." + destination.name + ".",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def reserve_run(output: Path, overwrite: bool = False) -> Generator[None]:
    """Refuse accidental artifact replacement and concurrent CLI runs.

    Explicit overwrite permits replacement of matching reports; unrelated files
    are retained. Checkpoints remain after failure. No experiment is resumed.
    """
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".run.lock"
    lock.touch(exist_ok=False)
    try:
        if not overwrite and any(path != lock for path in output.iterdir()):
            raise FileExistsError("Output directory is not empty; choose another output or --overwrite")
        yield
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def reserve_report(destination: Path, overwrite: bool = False) -> Generator[None]:
    """Claim one library-run report, preserving existing measurements by default."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_suffix(destination.suffix + ".lock")
    lock.touch(exist_ok=False)
    try:
        if destination.exists() and not overwrite:
            raise FileExistsError("Report exists; choose another output or explicitly enable overwrite")
        yield
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def native_cache(directory: Path | None = None) -> Generator[None]:
    """Scope native DSPy cache setup and restore the application's previous cache."""
    missing = object()
    previous = vars(dspy).get("cache", missing)
    dspy.configure_cache(
        enable_disk_cache=directory is not None,
        enable_memory_cache=True,
        disk_cache_dir=str(directory) if directory is not None else None,
    )
    owned = dspy.cache
    try:
        yield
    finally:
        try:
            if directory is not None:
                owned.disk_cache.close()
        finally:
            if previous is missing:
                del dspy.cache
            else:
                dspy.cache = previous


def configure_logging(level: str) -> None:
    """Configure CLI logging explicitly; importing libraries installs no handlers."""
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def execute_recipe(settings: RecipeSettings, recipe: Recipe) -> CompleteReport | None:
    """Inspect offline, or run this recipe with an explicitly configured native LM."""
    if settings.list:
        print(recipe.name)
        return None
    if not settings.run:
        print(json.dumps({"recipe": recipe.name, "settings": settings.model_dump(mode="json")}, indent=2))
        return None
    from dspy_structure_cookbook.driver import ExperimentDriver

    configure_logging(settings.log_level)
    settings = resolve_credentials(settings)
    with reserve_run(settings.output, settings.overwrite), native_cache(settings.cache_dir):
        counter = CallCounter(report_every=25)
        lm = build_lm(settings.task, callbacks=[counter])
        metadata = settings.task.public_metadata()
        metadata.update(python=platform.python_version(), dspy=dspy.__version__, optuna=optuna.__version__)
        try:
            with dspy.context(lm=lm, adapter=dspy.JSONAdapter(), max_history_size=100000):
                return ExperimentDriver(recipe, settings, lm=lm, counter=counter, metadata=metadata).run()
        finally:
            lm.close()


def run_recipe(
    name: Recipe | str,
    *,
    lm,
    counter,
    metadata,
    selection_size,
    test_size,
    seed,
    trials,
    sampler_name,
    call_penalty,
    output,
    sampler=None,
):
    """Compatibility function; new examples construct ExperimentDriver explicitly."""
    from dspy_structure_cookbook.driver import ExperimentData, ExperimentDriver
    from dspy_structure_cookbook.strategies import NativeStrategy, SamplerStrategy

    recipe = build_recipe(name) if isinstance(name, str) else name
    data = (
        ExperimentData(*load_splits(name, selection_size=selection_size, test_size=test_size, seed=seed))
        if isinstance(name, str)
        else None
    )
    settings = RecipeSettings(
        selection_size=selection_size,
        test_size=test_size,
        seed=seed,
        trials=trials,
        call_penalty=call_penalty,
        output=output,
    )
    strategy = NativeStrategy(sampler_name) if sampler is None else SamplerStrategy(sampler_name, sampler)
    return ExperimentDriver(
        recipe, settings, lm=lm, counter=counter, metadata=metadata, strategy=strategy, data=data
    ).run()


class CatalogSettings(RecipeSettings):
    """Optional finite cookbook launcher; individual recipe CLIs are independent."""

    tasks: list[str] = Field(default_factory=lambda: list(TASK_NAMES))

    def cli_cmd(self):
        if (
            not self.tasks
            or len(set(self.tasks)) != len(self.tasks)
            or any(name not in TASK_NAMES for name in self.tasks)
        ):
            raise ValueError("Choose distinct recipe names from the explicit cookbook catalog")
        if self.list:
            print("\n".join(self.tasks))
            return
        for name in self.tasks:
            selected = self.model_copy(update={"output": self.output / name})
            execute_recipe(selected, build_recipe(name))


def main(default_tasks=None):
    """Launch native Pydantic CLI parsing; no environment/dotenv loading by default."""
    if default_tasks:
        CliApp.run(CatalogSettings, tasks=list(default_tasks))
    else:
        CliApp.run(CatalogSettings)


if __name__ == "__main__":
    main()
