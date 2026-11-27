"""Compare context-conditioned DecisionSampler with native Random/TPE on BoolQ."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import urllib.request
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import dspy
import optuna

from dspy_structure import (
    DecisionSampler,
    OptunaHistoryMiddleware,
    ProgramDescriptionMiddleware,
    SourceCodeMiddleware,
)
from dspy_structure_cookbook.data import load_splits
from dspy_structure_cookbook.run import CallCounter, ollama_metadata, run_recipe, usage_since, write_report
from dspy_structure_cookbook_decision.context import CompactHistoryMiddleware, TaskContextMiddleware
from dspy_structure_cookbook_decision.provider import (
    DECISION_MODEL,
    HF_REPOSITORY,
    HF_REVISION,
    TASK_MODEL,
    decision_lm,
    load_key,
    ollama_capability_origin,
    verify_task_model,
)

POLICIES = ("random", "tpe", "decision", "decision-no-history")


class CaptureContext:
    """Observe the final public selection context without changing its contract.

    This records JSON for the cookbook evidence, without providers, factories or
    hidden evaluations. The sampler still owns every actual selection.
    """

    def __init__(self):
        self.records = []

    def __call__(self, context, environment):
        self.records.append({"trial": environment.trial.number, "context": json.loads(context.to_json(24000))})
        return context


def model_catalog(model):
    """Snapshot public model pricing/capabilities without sending credentials."""
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as response:
        records = json.load(response)["data"]
    selected = next((item for item in records if item["id"] == model), None)
    if selected is None:
        raise ValueError("Decision model is absent from the current OpenRouter catalog")
    return {key: selected.get(key) for key in ("id", "pricing", "context_length", "supported_parameters")}


def make_sampler(policy, *, selector, selection, provenance, task_model, call_penalty, seed, capture):
    """Use the same portfolio/objective with native or context-conditioned search."""
    if policy == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if policy == "tpe":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=2)
    if policy not in ("decision", "decision-no-history"):
        raise ValueError("Unknown cookbook search policy")
    middleware = []
    if policy == "decision":
        middleware.append(OptunaHistoryMiddleware(max_trials=4))
        middleware.append(CompactHistoryMiddleware())
    middleware.extend(
        [
            ProgramDescriptionMiddleware(),
            SourceCodeMiddleware(max_chars=1600),
            TaskContextMiddleware(selection, provenance, task_model=task_model, call_penalty=call_penalty),
            capture,
        ]
    )
    return DecisionSampler(lm=selector, middleware=middleware, history=False, seed=seed, max_context_chars=24000)


def comparison(reports, destination):
    """Write measured quality and separate task/selector costs for each policy."""
    if not reports:
        raise ValueError("At least one completed decision experiment is required")
    rows = []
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
    with (destination / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def selector_usage(selector, counter, before, sampler, catalog, model):
    """Keep selector work separate, including work spent on a failed study."""
    used = (
        usage_since(selector, counter, before)
        if selector
        else {
            "logical_lm_calls": 0,
            "failed_logical_lm_calls": 0,
            "prompt_tokens_reported": 0,
            "completion_tokens_reported": 0,
        }
    )
    pricing = catalog["pricing"] if catalog else {}
    used.update(
        decision_invocations=getattr(sampler, "decision_calls", 0),
        model=model if isinstance(sampler, DecisionSampler) else None,
        cache=False,
        estimated_cost_usd=used["prompt_tokens_reported"] * float(pricing.get("prompt", 0))
        + used["completion_tokens_reported"] * float(pricing.get("completion", 0)),
        cost_note="Estimate from reported tokens and public catalog rates; not an invoice, excludes unreported usage/fees and may overestimate cached input billing.",
    )
    return used


def main():
    """Describe offline, or explicitly opt into local inference and paid selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Make real local task and OpenRouter selector calls")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--base-url", default="http://127.0.0.1:11435")
    parser.add_argument("--decision-model", default=DECISION_MODEL)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--selection-size", type=int, default=8)
    parser.add_argument("--test-size", type=int, default=16)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--call-penalty", type=float, default=0)
    parser.add_argument("--output", type=Path, default=Path("evidence/cookbook-decision"))
    args = parser.parse_args()
    if not args.run:
        print(
            json.dumps(
                {
                    "task": "BoolQ",
                    "task_model": TASK_MODEL,
                    "decision_model": args.decision_model,
                    "policies": args.policies,
                    "live_opt_in": "Add --run; OPENAI_API_KEY is read only for decision policies",
                },
                indent=2,
            )
        )
        return
    if min(args.selection_size, args.test_size) <= 0 or args.trials < 4:
        parser.error("positive sample sizes and at least four trials are required for actual sampled decisions")
    if not math.isfinite(args.call_penalty) or args.call_penalty < 0:
        parser.error("call penalty must be finite and nonnegative")
    if len(set(args.policies)) != len(args.policies):
        parser.error("select each policy at most once")
    semantic = any(policy.startswith("decision") for policy in args.policies)
    key = load_key(args.env_file) if semantic else None
    catalog = model_catalog(args.decision_model) if semantic else None
    metadata = ollama_metadata(args.base_url, TASK_MODEL)
    metadata["huggingface_model_sha256"] = verify_task_model(metadata["origin"])
    metadata.update(
        python=platform.python_version(),
        dspy=dspy.__version__,
        optuna=optuna.__version__,
        huggingface_repository=HF_REPOSITORY,
        huggingface_revision=HF_REVISION,
        generation={
            "temperature": 0,
            "seed": args.seed,
            "max_tokens": 256,
            "num_ctx": 4096,
            "engine": "litellm",
            "provider": "ollama_chat",
            "num_retries": 0,
            "adapter": "JSONAdapter",
            "capability_api_base": metadata["origin"],
            "litellm_mode": "PRODUCTION (explicit dotenv loading only)",
        },
    )
    safe_model = {
        "huggingface_repository": HF_REPOSITORY,
        "huggingface_revision": HF_REVISION,
        "ollama_tag": TASK_MODEL,
        "model_digest": metadata["model"]["digest"],
        "quantization": metadata["model"].get("details", {}).get("quantization_level"),
        "provider": "local Ollama",
    }
    selection, _, provenance = load_splits(
        "boolq", selection_size=args.selection_size, test_size=args.test_size, seed=args.seed
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(
        {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "task": metadata,
            "decision_model_catalog": catalog,
            "decision_generation": {
                "engine": "lm15",
                "api_base": "https://openrouter.ai/api/v1",
                "temperature": 0,
                "max_tokens": 384,
                "num_retries": 0,
                "timeout_seconds": 90,
                "cache": False,
                "adapter": "native JSONAdapter and rich Choice",
            },
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("dspy", "optuna", "litellm", "datasets", "python-dotenv")
            },
            "source_sha256_lf": {
                path.name: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
                for path in sorted(Path(__file__).parent.glob("*.py"))
            },
            "dependency_source_sha256_lf": {
                module: hashlib.sha256(
                    Path(import_module(module).__file__).read_text(encoding="utf-8").encode()
                ).hexdigest()
                for module in (
                    "dspy_structure_cookbook.run",
                    "dspy_structure_cookbook.data",
                    "dspy_structure_cookbook_boolq.recipe",
                )
            },
        },
        args.output / "environment.json",
    )
    # Successful task responses may be reused across policies; selector responses
    # are deliberately uncached so history changes are observed by the provider.
    cache = Path(".cookbook-cache") / (metadata["model"]["digest"][:16] + "-decision-task")
    dspy.configure_cache(enable_disk_cache=True, enable_memory_cache=True, disk_cache_dir=str(cache))
    task_counter, selector_counter = CallCounter(), CallCounter()
    task_lm = dspy.LM(
        f"ollama_chat/{TASK_MODEL}",
        engine="litellm",
        model_type="chat",
        api_base=metadata["origin"],
        api_key="ollama",
        temperature=0,
        seed=args.seed,
        max_tokens=256,
        num_ctx=4096,
        num_retries=0,
        timeout=120,
        cache=True,
        callbacks=[task_counter],
    )
    selector = None
    reports = []
    logging.getLogger("dspy.evaluate.evaluate").setLevel(logging.WARNING)
    try:
        selector = decision_lm(key, model=args.decision_model, callbacks=[selector_counter]) if semantic else None
        with (
            ollama_capability_origin(metadata["origin"]),
            dspy.context(lm=task_lm, adapter=dspy.JSONAdapter(), max_history_size=100000),
        ):
            for policy in args.policies:
                capture = CaptureContext()
                sampler = make_sampler(
                    policy,
                    selector=selector,
                    selection=selection,
                    provenance=provenance,
                    task_model=safe_model,
                    call_penalty=args.call_penalty,
                    seed=args.seed,
                    capture=capture,
                )
                before = selector_counter.calls, selector_counter.failures, len(selector.history) if selector else 0
                destination = args.output / policy / "boolq" / f"{policy}-seed{args.seed}.json"
                report = None
                try:
                    report = run_recipe(
                        "boolq",
                        lm=task_lm,
                        counter=task_counter,
                        metadata=metadata,
                        selection_size=args.selection_size,
                        test_size=args.test_size,
                        seed=args.seed,
                        trials=args.trials,
                        sampler_name=policy,
                        sampler=sampler,
                        call_penalty=args.call_penalty,
                        output=args.output / policy,
                    )
                except BaseException as error:
                    report = json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else {}
                    report.update(failed_phase=report.get("status"), status="failed", error_type=type(error).__name__)
                    raise
                finally:
                    if report is not None:
                        report["selector"] = selector_usage(
                            selector, selector_counter, before, sampler, catalog, args.decision_model
                        )
                        report["context_records"] = capture.records
                        report["context_ablation"] = (
                            "No previous-trial history"
                            if policy == "decision-no-history"
                            else "Bounded completed-trial history"
                            if policy == "decision"
                            else "No decision model"
                        )
                        write_report(report, destination)
                reports.append(report)
                comparison(reports, args.output)
    finally:
        task_lm.close()
        if selector is not None:
            selector.close()


def cli():
    """Keep unexpected provider error details out of terminal credential logs."""
    try:
        main()
    except Exception as error:
        print(f"Experiment failed ({type(error).__name__}); inspect the checkpoint's status and error_type.")
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli()
