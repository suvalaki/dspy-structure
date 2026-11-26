"""Small conditional-search benchmark; semantic evidence is explicitly mocked.

Run ``uv run python -m benchmarks.run --seeds 0 1 --budget 8 --output evidence/benchmark.json``.
This harness measures mechanics and stochastic search on a synthetic task.
Uniform mocked decision evidence ignores semantics: ablations verify context
plumbing and do not measure a live semantic model or establish superiority.
"""

import argparse
import csv
import json
import platform
import time
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import dspy
import optuna

from dspy_structure import (
    DecisionSampler,
    ProgramDescriptionMiddleware,
    SourceCodeMiddleware,
    StructuralOptimizer,
)
from dspy_structure.resolver import resolve
from examples.conditional import PairProgram, dataset, make_registry, metric
from examples.offline_provider import offline_decision_lm

POLICIES = (
    "random",
    "tpe",
    "tpe_multivariate_group",
    "semantic_mock_prior",
    "semantic_mock_history",
    "semantic_mock_descriptions",
    "semantic_mock_source",
)


def exhaustive_reference() -> list[dict]:
    """Evaluate all eleven architectures through native FixedTrial and Evaluate."""
    snapshot = make_registry().snapshot()
    configurations = [{"shared::strategy": strategy} for strategy in ["identity", "double"]]
    for first, second in product(["zero", "plus_one", "minus_one"], repeat=2):
        configurations.append(
            {
                "shared::strategy": "staged",
                "root.a:first::staged.a:adjuster": first,
                "root.a:second::staged.a:adjuster": second,
            }
        )
    records = []
    for params in configurations:
        concrete = resolve(PairProgram(), snapshot, optuna.trial.FixedTrial(params)).program
        evaluated = dspy.Evaluate(devset=dataset(), metric=metric, display_progress=False)(concrete)
        records.append({"params": params, "score": evaluated.score, "metric_calls": len(dataset())})
    return records


def make_sampler(policy: str, seed: int, lm=None):
    """Configure native baselines or a semantic context ablation."""
    if policy == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if policy == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if policy == "tpe_multivariate_group":
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    if policy not in POLICIES:
        raise ValueError("Unknown benchmark policy.")
    middleware = []
    if policy in {"semantic_mock_descriptions", "semantic_mock_source"}:
        middleware.append(ProgramDescriptionMiddleware())
    if policy == "semantic_mock_source":
        middleware.append(SourceCodeMiddleware())
    return DecisionSampler(lm=lm, seed=seed, history=policy != "semantic_mock_prior", middleware=middleware)


def run_benchmark(*, seeds: list[int], budget: int) -> dict:
    """Run bounded, unforced searches with identical full metric budgets.

    Returns raw exhaustive reference, per-trial rows and per-run summaries.
    No optimum is enqueued, and duplicate configurations are evaluated normally.
    """
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("Provide one or more integer seeds.")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("budget must be a positive integer.")
    exhaustive = exhaustive_reference()
    optimum = max(record["score"] for record in exhaustive)
    rows = []
    summaries = []
    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        for policy, seed in product(POLICIES, seeds):
            is_mock = policy.startswith("semantic_mock")
            manager = offline_decision_lm() if is_mock else nullcontext((None, []))
            with manager as (lm, requests):
                sampler = make_sampler(policy, seed, lm)
                optimizer = StructuralOptimizer(
                    registry=make_registry(), metric=metric, sampler=sampler, max_full_evals=budget, track_stats=True
                )
                start = time.perf_counter()
                optimizer.compile(PairProgram(), trainset=dataset(), valset=dataset())
                elapsed = time.perf_counter() - start
                seen = set()
                metric_calls = 0
                decision_calls = 0
                best_score = None
                trials = optimizer.study.trials
                first_start = trials[0].datetime_start
                for trial in trials:
                    metric_calls += trial.user_attrs.get("metric_calls", 0)
                    decision_calls += len(trial.user_attrs.get("decision_probabilities", {}))
                    if trial.state == optuna.trial.TrialState.COMPLETE:
                        seen.add(json.dumps(trial.params, sort_keys=True))
                        best_score = trial.value if best_score is None else max(best_score, trial.value)
                    trial_elapsed = (trial.datetime_complete - first_start).total_seconds()
                    rows.append(
                        {
                            "policy": policy,
                            "seed": seed,
                            "trial": trial.number,
                            "state": trial.state.name,
                            "params": dict(trial.params),
                            "score": trial.value,
                            "best_score": best_score,
                            "metric_calls": metric_calls,
                            "decision_calls": decision_calls,
                            "unique_architectures": len(seen),
                            "elapsed_seconds": trial_elapsed,
                        }
                    )
                summaries.append(
                    {
                        "policy": policy,
                        "seed": seed,
                        "best_score": optimizer.study.best_value,
                        "exhaustive_optimum": optimum,
                        "trials": len(trials),
                        "metric_calls": metric_calls,
                        "metric_call_limit": budget * len(dataset()),
                        "unique_architectures": len(seen),
                        "decision_calls": sampler.decision_calls if is_mock else 0,
                        "mock_http_requests": len(requests),
                        "elapsed_seconds": elapsed,
                    }
                )
    finally:
        optuna.logging.set_verbosity(previous_verbosity)
    return {
        "conditions": {
            "task": "deterministic synthetic integer transformations",
            "semantic_evidence": "mocked uniform Jev HTTP responses; semantic content ignored",
            "claim": "mechanics only; no live model or semantic quality comparison",
            "seeds": seeds,
            "budget_full_evals": budget,
            "validation_examples": len(dataset()),
            "python": platform.python_version(),
            "dspy": dspy.__version__,
            "optuna": optuna.__version__,
            "lm_usage": "unavailable: mocked HTTP evidence reports no token usage",
            "tpe_startup_trials": 10,
            "note": "Budgets below ten trials primarily exercise native TPE startup sampling.",
        },
        "exhaustive_reference": exhaustive,
        "runs": summaries,
        "trials": rows,
    }


def write_results(result: dict, output: Path) -> None:
    """Retain full JSON evidence plus a flat per-trial CSV beside it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = [{**row, "params": json.dumps(row["params"], sort_keys=True)} for row in result["trials"]]
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Execute a bounded offline benchmark CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--budget", type=int, default=8, help="Full validation-set equivalents per run.")
    parser.add_argument("--output", type=Path, default=Path("evidence/benchmark.json"))
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    result = run_benchmark(seeds=args.seeds, budget=args.budget)
    write_results(result, args.output)
    print(json.dumps({"output": str(args.output), "runs": len(result["runs"]), "architectures": 11}, indent=2))


if __name__ == "__main__":
    main()
