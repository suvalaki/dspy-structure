"""Prepare native decision calls with typed core middleware, entirely offline.

Run this after examples.semantic. Task programs are deterministic Python; only
the final decision-provider HTTP boundary is mocked. Uniform probabilities show
the preparation and nested-selection mechanics, not a model's search quality.
"""

import json
from dataclasses import replace

import dspy
import optuna

from dspy_structure import DecisionSampler
from dspy_structure.decision import (
    ContractContext,
    ContractExamples,
    DecisionCall,
    DecisionContext,
    ImplementationCode,
    ImplementationContext,
    ObjectiveContext,
    TaskContext,
    TrialHistory,
    TrialObservations,
)
from examples.nested import Adjust, Task, dataset, make_registry, metric
from examples.offline_provider import offline_decision_lm


def explain_current_choice(call: DecisionCall, context: DecisionContext) -> DecisionCall:
    """A plain callable can change evidence, instructions and choice descriptions."""
    # Each component decision starts with a fresh predictor and evidence object.
    # Alter this call, rather than mutating shared state between trials.
    predictor = call.predictor
    predictor.signature = predictor.signature.with_instructions(
        predictor.signature.instructions + " Prefer evidence about complete evaluated programs."
    )

    # set_criteria changes descriptions while DSPy validates the same labels.
    # The sampler additionally protects the eligible IDs, output type and LM.
    criteria = predictor.get_criteria("selection")
    predictor.set_criteria(
        "selection", {key: f"Registered option: {description}" for key, description in criteria.items()}
    )

    # Return the same typed call structure. The optimizer state is available to
    # this function; only evidence explicitly included here reaches the model.
    evidence = call.evidence.model_copy(
        update={
            "additional": {
                **call.evidence.additional,
                "choice_note": {
                    "parameter_id": context.parameter_id,
                    "already_selected": dict(call.evidence.selections),
                },
            }
        }
    )
    return replace(call, evidence=evidence)


def run_example() -> dict:
    """Compose reusable core stages and inspect the actual mocked native requests."""
    registry = make_registry()

    # These are examples of task contracts, not demonstrations of a preferred
    # sampler choice. Application code chooses which examples may be disclosed.
    examples = {
        Task: [dspy.Example(x=2, y=9).with_inputs("x")],
        Adjust: [dspy.Example(x=4, y=5).with_inputs("x")],
    }

    with offline_decision_lm() as (decision_lm, requests):
        sampler = DecisionSampler(
            lm=decision_lm,
            seed=7,
            # Supplying middleware replaces the default tuple. List the base
            # stages explicitly so the entire preparation order is visible.
            middleware=(
                ContractContext(),
                ObjectiveContext(
                    metric="integer transformation score",
                    scale=(0, 100),
                    description="Mean 1/(1 + absolute error), reported as a percentage by native Evaluate.",
                ),
                TaskContext({"goal": "Produce y = 4*x + 1 using the registered pre-existing modules."}),
                ContractExamples(examples=examples, limit=1),
                TrialHistory(recent=2, include_best=True),
                TrialObservations(keys=("quality_percent",)),
                # Offset is registered several times with different bound delta
                # values. This explicit material distinguishes those variants.
                ImplementationContext(
                    {
                        "zero": "Offset receives base + 0.",
                        "plus_one": "Offset receives base + 1.",
                        "minus_one": "Offset receives base - 1.",
                    }
                ),
                # Add source alongside the authored details; both are retained.
                # Source is prepared from explicitly registered classes without
                # constructing them. It does not recover adapter-bound settings.
                ImplementationCode(registry=registry, max_chars_per_component=2000),
                explain_current_choice,
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        # This teaching initialization guarantees that middleware is exercised
        # for nested children. It is not a sampler-performance comparison.
        study.enqueue_trial({"root": "staged"})
        evaluator = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)

        def objective(trial):
            program = registry.build(Task, trial, base=0)
            score = float(evaluator(program).score)
            # Later decisions may use evidence from this existing evaluation.
            # Recording it creates no additional model or metric calls.
            trial.set_user_attr("observations", {"quality_percent": score})
            trial.set_user_attr("decision_probabilities", sampler.decisions.pop(trial.number, {}))
            return score

        study.optimize(objective, n_trials=3)

    assert any(".a:" in item["evidence"]["parameter_id"] for item in requests)
    assert all(isinstance(item["evidence"], dict) for item in requests)
    assert all("choice_note" in item["evidence"]["additional"] for item in requests)
    assert all(
        description.startswith("Registered option:")
        for item in requests
        for description in item["question"]["criteria"].values()
    )
    assert any(item["history_records"] for item in requests)
    return {
        "trials": len(study.trials),
        "best_score": study.best_value,
        "mock_native_decisions": len(requests),
        "nested_decisions": sum(".a:" in item["evidence"]["parameter_id"] for item in requests),
        "structured_evidence": True,
        "source_available": all(
            details["code"]["available"]
            for item in requests
            for details in item["evidence"]["implementations"].values()
        ),
        "evidence": "uniform mocked probabilities; no semantic performance claim",
    }


def main() -> None:
    """Execute the bounded offline lesson."""
    print(json.dumps(run_example(), indent=2))


if __name__ == "__main__":
    main()
