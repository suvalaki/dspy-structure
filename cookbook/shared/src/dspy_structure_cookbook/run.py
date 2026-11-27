"""Run opt-in, bounded local-Ollama experiments on pinned public datasets."""

import argparse
import importlib
import json
import logging
import os
import platform
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import dspy
import optuna
from dspy.utils.callback import BaseCallback

from dspy_structure import DecisionSampler, ScoringResult, StructuralOptimizer, resolve_program
from dspy_structure_cookbook.data import TASKS, load_splits, squad_exact_match


class CallCounter(BaseCallback):
    """Count native logical LM attempts, including cache hits and failed calls."""

    def __init__(self, report_every=0):
        self.calls = 0
        self.failures = 0
        self.report_every = report_every
        self._lock = threading.Lock()

    def on_lm_start(self, call_id, instance, inputs):
        with self._lock:
            self.calls += 1
            if self.report_every and self.calls % self.report_every == 0:
                print(f"Local LM logical calls: {self.calls}", flush=True)

    def on_lm_end(self, call_id, outputs, exception):
        if exception is not None:
            with self._lock:
                self.failures += 1


def ollama_metadata(base_url: str, model: str) -> dict:
    """Check an explicitly chosen Ollama endpoint and reject cloud-backed tags.

    Args:
        base_url: Ollama origin, optionally ending in /v1.
        model: Exact installed local model tag.

    Returns:
        JSON-compatible server version and installed model identity.
    """
    origin = base_url.rstrip("/").removesuffix("/v1")
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("base_url must be an HTTP(S) Ollama origin")

    def get(route):
        with urllib.request.urlopen(origin + route, timeout=15) as response:
            return json.load(response)

    models = get("/api/tags")["models"]
    record = next((item for item in models if item.get("name") == model), None)
    if record is None:
        raise ValueError(f"Local model {model!r} is not installed; pull it with Ollama first")
    if record.get("remote_model") or record.get("remote_host") or model.endswith(":cloud"):
        raise ValueError("Cookbook measurements require a downloaded local model, not a cloud tag")
    return {"origin": origin, "server_version": get("/api/version")["version"], "model": record}


def usage_since(lm, counter, before):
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


def evaluate(program, examples, recipe, lm, counter, metric=None):
    """Measure a fixed program with native Evaluate and retain per-row outcomes."""
    before = counter.calls, counter.failures, len(lm.history)
    started = time.perf_counter()
    metric_calls = 0

    def counted_metric(example, prediction):
        nonlocal metric_calls
        metric_calls += 1
        return (metric or recipe.metric)(example, prediction)

    evaluation = dspy.Evaluate(
        devset=examples,
        metric=counted_metric,
        num_threads=1,
        display_progress=False,
        display_table=False,
        max_errors=len(examples) + 1,
        failure_score=0,
    )(program)
    measured = usage_since(lm, counter, before)
    measured.update(quality_percent=evaluation.score, elapsed_seconds=time.perf_counter() - started)
    measured["metric_calls"] = metric_calls
    measured["mean_logical_lm_calls"] = measured["logical_lm_calls"] / len(examples)
    rows = []
    for example, prediction, score in evaluation.results:
        answer = getattr(prediction, "answer", None)
        row = {"example_id": example.example_id, "prediction": answer, "score": float(score)}
        if answer is None:
            row["error"] = "No parsed answer; native evaluation assigned failure_score=0"
        if recipe.name == "squad":
            row["exact_match"] = 0.0 if answer is None else squad_exact_match(example, prediction)
        rows.append(row)
    measured["prediction_failures"] = sum(row["prediction"] is None for row in rows)
    if recipe.name == "squad":
        measured["exact_match_percent"] = 100 * sum(row["exact_match"] for row in rows) / len(rows)
    measured["rows"] = rows
    return measured


class CookbookScoring:
    """Whole-program accuracy/F1 with an optional logical-call penalty."""

    def __init__(self, recipe, lm, counter, call_penalty):
        self.recipe, self.lm, self.counter = recipe, lm, counter
        self.call_penalty = call_penalty

    def estimate_metric_calls(self, context):
        return len(context.valset)

    def score(self, program, context):
        measured = evaluate(
            program, context.valset, self.recipe, self.lm, self.counter, context.budget.wrap(self.recipe.metric)
        )
        objective = measured["quality_percent"] - self.call_penalty * measured["mean_logical_lm_calls"]
        return ScoringResult(objective, measured)


def build_recipe(name):
    """Import one explicitly listed recipe, without scanning or portfolio acquisition."""
    return importlib.import_module(f"dspy_structure_cookbook_{name}.recipe").build()


def write_report(report, destination):
    """Replace a complete report atomically without truncating its predecessor."""
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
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
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_recipe(
    name,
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
    """Select entirely on development data, then assess fixed programs on held-out rows."""
    recipe = build_recipe(name)
    selection, heldout, provenance = load_splits(name, selection_size=selection_size, test_size=test_size, seed=seed)
    destination = output / name / f"{sampler_name}-seed{seed}.json"
    report = {
        "status": "selection_in_progress",
        "recipe": name,
        "title": recipe.title,
        "metric": recipe.metric_name,
        "dataset": provenance,
        "environment": metadata,
        "conditions": {
            "seed": seed,
            "trials": trials,
            "selection_size": len(selection),
            "heldout_size": len(heldout),
            "sampler": sampler_name,
            "tpe_startup_trials": 2,
            "call_penalty": call_penalty,
            "objective": "quality_percent - call_penalty * mean_logical_lm_calls",
            "enqueued_references": list(recipe.references),
            "heldout_policy": "No held-out evaluation until selection is complete; no test-driven reselection",
            "cache_policy": "Native DSPy request cache shared within this model-digest namespace",
            "usage_note": "Logical calls include cache hits. Empty history usage means cached or unreported; failed calls may have no token usage. HTTP retries are disabled; HTTP requests are not separately instrumented.",
        },
        "topology": recipe.topology,
        "reference_params": recipe.references,
    }
    write_report(report, destination)
    if sampler is None:
        sampler = (
            optuna.samplers.RandomSampler(seed=seed)
            if sampler_name == "random"
            else optuna.samplers.TPESampler(seed=seed, n_startup_trials=2)
        )
    semantic = isinstance(sampler, DecisionSampler)
    if semantic:
        report["conditions"]["tpe_startup_trials"] = None
    study = optuna.create_study(direction="maximize", sampler=sampler)
    for params in recipe.references.values():
        study.enqueue_trial(params)
    scoring = CookbookScoring(recipe, lm, counter, call_penalty)
    optimizer = StructuralOptimizer(
        registry=recipe.registry,
        scoring=scoring,
        max_full_evals=trials,
        study=study,
        track_stats=semantic,
        study_identity=f"cookbook:{name}:{metadata['model']['digest']}:{seed}",
    )

    def checkpoint(study):
        report["trials"] = [
            {
                "number": item.number,
                "state": item.state.name,
                "params": dict(item.params),
                "objective": item.value,
                "metric_calls": item.user_attrs.get("metric_calls"),
                "observations": item.user_attrs.get("scoring_observations", {}),
                **({"semantic_decisions": item.user_attrs.get("decision_probabilities", {})} if semantic else {}),
            }
            for item in study.trials
        ]
        write_report(report, destination)

    started = time.perf_counter()
    try:
        winner = optimizer.compile(recipe.student, valset=selection, n_trials=trials)
    except BaseException as error:
        report["status"] = "selection_failed"
        report["error_type"] = type(error).__name__
        raise
    finally:
        if semantic:
            report["decision_calls_selection"] = sampler.decision_calls
        checkpoint(study)
    report["selection_seconds"] = time.perf_counter() - started
    report["selection_metric_calls"] = optimizer.budget.used
    report["metric_call_limit"] = trials * len(selection)
    report["best_params"] = dict(study.best_params)
    report["best_selection_objective"] = study.best_value
    report["status"] = "heldout_in_progress"
    write_report(report, destination)
    report["heldout_references"] = {}
    for label, params in recipe.references.items():
        program = resolve_program(recipe.student, registry=recipe.registry, params=params)
        print(f"{name}/{sampler_name}: held-out reference {label}", flush=True)
        report["heldout_references"][label] = evaluate(program, heldout, recipe, lm, counter)
        write_report(report, destination)
    print(f"{name}/{sampler_name}: held-out selected architecture", flush=True)
    report["heldout_selected"] = evaluate(winner, heldout, recipe, lm, counter)
    # Replay uses exact active params without evaluation or another selector call.
    before_replay = counter.calls
    replayed = optimizer.reconstruct(recipe.student, params=study.best_params)
    report["replay_materialized_without_calls"] = replayed is not winner and counter.calls == before_replay

    def topology(program):
        return [
            (path, type(module).__module__, type(module).__qualname__) for path, module in program.named_sub_modules()
        ]

    report["replay_topology_matches"] = topology(replayed) == topology(winner)
    report["replay_verified"] = report["replay_materialized_without_calls"] and report["replay_topology_matches"]
    report["heldout_metric_calls"] = (
        sum(item["metric_calls"] for item in report["heldout_references"].values())
        + report["heldout_selected"]["metric_calls"]
    )
    report["heldout_delta_vs_direct"] = (
        report["heldout_selected"]["quality_percent"] - report["heldout_references"]["direct"]["quality_percent"]
    )
    if semantic:
        report["decision_calls_after_assessment"] = sampler.decision_calls
    report["status"] = "complete"
    write_report(report, destination)
    print(
        f"{name}/{sampler_name}: complete; held-out delta={report['heldout_delta_vs_direct']:+.2f} points", flush=True
    )
    return report


def main(default_tasks=None):
    """Run explicitly requested local inference; imports and --list stay offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(default_tasks or TASKS))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--selection-size", type=int, default=12)
    parser.add_argument("--test-size", type=int, default=24)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--sampler", choices=("tpe", "random"), default="tpe")
    parser.add_argument("--call-penalty", type=float, default=0)
    parser.add_argument("--output", type=Path, default=Path("evidence/cookbook"))
    args = parser.parse_args()
    if args.list:
        print("\n".join(default_tasks or TASKS))
        return
    if min(args.selection_size, args.test_size, args.max_tokens) <= 0 or args.trials < 3 or args.call_penalty < 0:
        parser.error("positive sample/token sizes, at least three trials, and a nonnegative call penalty are required")
    metadata = ollama_metadata(args.base_url, args.model)
    metadata["python"] = platform.python_version()
    metadata["dspy"] = dspy.__version__
    metadata["optuna"] = optuna.__version__
    metadata["generation"] = {
        "temperature": 0,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "num_retries": 0,
        "engine": "litellm",
        "provider": "ollama_chat",
        "num_ctx": 4096,
        "adapter": "JSONAdapter",
    }
    cache_dir = Path(".cookbook-cache") / (metadata["model"]["digest"][:16] + "-ollama-chat")
    dspy.configure_cache(enable_disk_cache=True, enable_memory_cache=True, disk_cache_dir=str(cache_dir))
    counter = CallCounter(report_every=25)
    lm = dspy.LM(
        f"ollama_chat/{args.model}",
        model_type="chat",
        engine="litellm",
        api_base=metadata["origin"],
        api_key="ollama",
        temperature=0,
        seed=args.seed,
        max_tokens=args.max_tokens,
        num_ctx=4096,
        num_retries=0,
        timeout=120,
        cache=True,
        callbacks=[counter],
    )
    optuna.logging.set_verbosity(optuna.logging.INFO)
    logging.getLogger("dspy.evaluate.evaluate").setLevel(logging.WARNING)
    try:
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter(), max_history_size=100000):
            for name in args.tasks:
                run_recipe(
                    name,
                    lm=lm,
                    counter=counter,
                    metadata=metadata,
                    selection_size=args.selection_size,
                    test_size=args.test_size,
                    seed=args.seed,
                    trials=args.trials,
                    sampler_name=args.sampler,
                    call_penalty=args.call_penalty,
                    output=args.output,
                )
    finally:
        lm.close()


if __name__ == "__main__":
    main()
