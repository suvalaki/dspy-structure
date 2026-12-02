"""Bounded synthetic categorical search with identical explicit initialization.

The semantic model's uniform HTTP responses are mocked and ignore context.
This verifies mechanics, not semantic superiority. Historical 0.1 reports use
an earlier construction API and must not be relabeled as fresh results.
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

from dspy_structure import DecisionSampler
from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ExcludeEvaluated,
    ImplementationContext,
    ObjectiveContext,
    TrialHistory,
)
from examples.nested import (
    Task,
    architecture_catalog,
    dataset,
    implementation_details,
    make_architecture_registry,
    make_registry,
    metric,
)
from examples.offline_provider import offline_decision_lm

POLICIES = ("random", "tpe", "tpe_multivariate_group", "semantic_mock_prior", "semantic_mock_history")


def exhaustive_reference() -> list[dict]:
    """Evaluate the eleven supplied architectures through native FixedTrial."""
    registry = make_registry()
    evaluator = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)
    return [
        {
            "architecture_id": identifier,
            "params": params,
            "score": evaluator(registry.build(Task, optuna.trial.FixedTrial(params), base=0)).score,
            "metric_calls": len(dataset()),
        }
        for identifier, params in architecture_catalog().items()
    ]


def make_sampler(policy: str, seed: int, lm=None):
    """Supply a native sampler or native-Choice probability bridge."""
    if policy == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if policy == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if policy == "tpe_multivariate_group":
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    if policy not in POLICIES:
        raise ValueError("Unknown benchmark policy")
    return DecisionSampler(
        lm=lm,
        seed=seed,
        middleware=(
            ExcludeEvaluated(),
            ArchitectureContext(architecture_catalog()),
            ContractContext(),
            ObjectiveContext(),
            ImplementationContext(implementation_details()),
            TrialHistory(recent=0 if policy == "semantic_mock_prior" else None),
        ),
    )


def run_benchmark(*, seeds: list[int], budget: int) -> dict:
    """Run native objectives with identical domains, adapters, rows and attempted-trial limits.

    No optimum is enqueued. Native Random/TPE may repeat. Mock decision policies
    exclude completed architectures and stop at their eleven-entry catalog.
    Metric invocations are observed separately from decision provider requests.
    """
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("Provide one or more integer seeds")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("budget must be a positive integer")
    exhaustive = exhaustive_reference()
    optimum = max(record["score"] for record in exhaustive)
    rows, summaries = [], []
    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        for policy, seed in product(POLICIES, seeds):
            is_mock = policy.startswith("semantic_mock")
            manager = offline_decision_lm() if is_mock else nullcontext((None, []))
            with manager as (lm, requests):
                registry = make_architecture_registry()
                sampler = make_sampler(policy, seed, lm)
                study = optuna.create_study(direction="maximize", sampler=sampler)
                counter = {"used": 0}

                def counted_metric(example, prediction, trace=None, *, counter=counter):
                    counter["used"] += 1
                    return metric(example, prediction, trace)

                evaluator = dspy.Evaluate(
                    devset=dataset(), metric=counted_metric, num_threads=1, display_progress=False
                )

                def objective(trial, *, registry=registry, evaluator=evaluator, sampler=sampler, counter=counter):
                    before = counter["used"]
                    before_decisions = sampler.decision_calls if isinstance(sampler, DecisionSampler) else 0
                    try:
                        program = registry.build(Task, trial, base=0)
                        return evaluator(program).score
                    finally:
                        trial.set_user_attr("metric_calls", counter["used"] - before)
                        if isinstance(sampler, DecisionSampler):
                            trial.set_user_attr("decision_probabilities", sampler.decisions.pop(trial.number, {}))
                            trial.set_user_attr("native_decision_calls", sampler.decision_calls - before_decisions)

                start = time.perf_counter()
                trial_limit = min(budget, len(architecture_catalog())) if is_mock else budget
                study.optimize(objective, n_trials=trial_limit)
                elapsed = time.perf_counter() - start
                seen, metric_calls, decision_calls, best_score = set(), 0, 0, None
                trials = study.trials
                first_start = trials[0].datetime_start
                for trial in trials:
                    metric_calls += trial.user_attrs["metric_calls"]
                    decision_calls += trial.user_attrs.get("native_decision_calls", 0)
                    if trial.state == optuna.trial.TrialState.COMPLETE:
                        seen.add(json.dumps(trial.params, sort_keys=True))
                        best_score = trial.value if best_score is None else max(best_score, trial.value)
                    rows.append(
                        {
                            "policy": policy,
                            "seed": seed,
                            "trial": trial.number,
                            "state": trial.state.name,
                            "params": dict(trial.params),
                            "configuration": architecture_catalog()[trial.params["root"]],
                            "score": trial.value,
                            "best_score": best_score,
                            "metric_calls": metric_calls,
                            "decision_calls": decision_calls,
                            "unique_architectures": len(seen),
                            "elapsed_seconds": (trial.datetime_complete - first_start).total_seconds(),
                        }
                    )
                summaries.append(
                    {
                        "policy": policy,
                        "seed": seed,
                        "best_score": study.best_value,
                        "exhaustive_optimum": optimum,
                        "trials": len(trials),
                        "termination": "catalog_exhausted"
                        if is_mock and len(trials) == len(architecture_catalog())
                        else "attempt_limit",
                        "metric_calls": counter["used"],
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
            "construction_api": "0.2.0rc3 explicit class declarations and adapters",
            "protocol": "synthetic_complete_architecture_v2",
            "architecture_catalog": architecture_catalog(),
            "sampling_domain": "One root categorical variable with eleven complete architecture IDs for every policy",
            "repeat_policy": "Native Random/TPE may repeat; decision controls exclude completed architecture IDs",
            "task": "deterministic synthetic integer transformations",
            "initialization": "same fresh adapters and base=0 for every trial and policy",
            "semantic_evidence": "mocked uniform Jev HTTP responses; semantic content ignored",
            "claim": "mechanics only; no live model or semantic quality comparison",
            "seeds": seeds,
            "budget_full_evals": budget,
            "validation_examples": len(dataset()),
            "python": platform.python_version(),
            "dspy": dspy.__version__,
            "optuna": optuna.__version__,
            "lm_usage": "unavailable: mocked provider evidence reports no token usage",
            "tpe_startup_trials": 10,
            "note": "Budgets below ten trials primarily exercise native TPE startup sampling.",
        },
        "exhaustive_reference": exhaustive,
        "runs": summaries,
        "trials": rows,
    }


def write_results(result: dict, output: Path, *, overwrite: bool = False) -> None:
    """Write fresh JSON and CSV with explicit artifact replacement."""
    if not overwrite and (output.exists() or output.with_suffix(".csv").exists()):
        raise FileExistsError("Benchmark artifacts already exist; choose a new path or --overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = [{**row, "params": json.dumps(row["params"], sort_keys=True)} for row in result["trials"]]
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run a bounded offline CLI with fresh output paths by default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--budget", type=int, default=8, help="Native trials/full evaluations per run")
    parser.add_argument("--output", type=Path, default=Path("build/benchmark-complete-architectures.json"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    result = run_benchmark(seeds=args.seeds, budget=args.budget)
    write_results(result, args.output, overwrite=args.overwrite)
    print(json.dumps({"output": str(args.output), "runs": len(result["runs"]), "architectures": 11}, indent=2))


if __name__ == "__main__":
    main()
