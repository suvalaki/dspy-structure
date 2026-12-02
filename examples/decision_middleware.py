"""Prepare native decision calls with typed core middleware, entirely offline.

Run this after examples.semantic. Task programs are deterministic Python; only
the final decision-provider HTTP boundary is mocked. Uniform probabilities show
the preparation and complete-architecture selection mechanics, not a model's search quality.
"""

import json
from dataclasses import replace

import dspy
import optuna

from dspy_structure import DecisionSampler
from dspy_structure.decision import (
    ArchitectureContext,
    ContractContext,
    ContractExamples,
    DecisionCall,
    DecisionContext,
    ExcludeEvaluated,
    ImplementationCode,
    ImplementationContext,
    ObjectiveContext,
    TaskContext,
    TrialHistory,
    TrialObservations,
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


def explain_current_choice(call: DecisionCall, context: DecisionContext) -> DecisionCall:
    """A plain callable can change evidence and the shared selection instructions."""
    # Each architecture decision starts with a fresh predictor and evidence object.
    # Alter this call, rather than mutating shared state between trials.
    predictor = call.predictor
    predictor.signature = predictor.signature.with_instructions(
        predictor.signature.instructions + " Prefer evidence about complete evaluated programs."
    )

    # Working candidates belong to the call, outside model evidence. The native
    # question already lists their IDs; do not serialize the same list again.
    assert tuple(predictor.get_criteria("selection")) == tuple(candidate.id for candidate in call.candidates)
    # Describe how to use the shared catalogs once in the question. Architecture
    # criteria stay None because each ID is defined by evidence.architectures;
    # its components and bound settings are in evidence.implementations.
    # ObjectiveContext already set native DSPy's per-output instructions. Extend
    # that explicit override, rather than the field's lower-priority description.
    predictor.fields["selection"]["instructions"] += " Refer to the shared catalogs and scores."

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
    """Choose complete nested programs through one explicit architecture domain."""
    components = make_registry()
    registry = make_architecture_registry(components)
    architectures = architecture_catalog()

    # These are examples of task contracts, not demonstrations of a preferred
    # sampler choice. Application code chooses which examples may be disclosed.
    examples = {
        Task: [dspy.Example(x=2, y=9).with_inputs("x")],
    }

    with offline_decision_lm() as (decision_lm, requests):
        sampler = DecisionSampler(
            lm=decision_lm,
            seed=7,
            # Supplying middleware replaces the default tuple. List the base
            # stages explicitly so the entire preparation order is visible.
            middleware=(
                ExcludeEvaluated(),
                ArchitectureContext(architectures),
                ContractContext(),
                ObjectiveContext(
                    metric="integer transformation score",
                    scale=(0, 100),
                    description="Mean 1/(1 + absolute error), reported as a percentage by native Evaluate.",
                ),
                TaskContext({"goal": "Produce y = 4*x + 1 using the registered pre-existing modules."}),
                ContractExamples(examples=examples, limit=1),
                TrialHistory(),  # All completed results, without a hidden window.
                TrialObservations(keys=("quality_percent",)),
                # Offset is registered several times with different bound delta
                # values. This explicit material distinguishes those variants.
                ImplementationContext(implementation_details()),
                # Add source alongside the authored details; both are retained.
                # One source record is stored per Python class in evidence.sources.
                # Component IDs reference it through source_ref, so the three
                # Offset variants share source while retaining distinct deltas.
                # No class is constructed and adapter-bound settings are not inferred.
                ImplementationCode(registry=components, max_chars_per_component=2000),
                explain_current_choice,
            ),
        )
        study = optuna.create_study(direction="maximize", sampler=sampler)
        # The first native decision sees all eleven complete architectures.
        # Each ordinary adapter replays its nested child settings via FixedTrial;
        # execution remains the original nested DSPy/Python program.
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

    assert all(item["evidence"]["parameter_id"] == "root" for item in requests)
    assert [len(item["candidate_ids"]) for item in requests] == [11, 10, 9]
    assert all(item["evidence"]["architectures"] == architectures for item in requests)
    assert len({trial.params["root"] for trial in study.trials}) == len(study.trials)
    assert all(isinstance(item["evidence"], dict) for item in requests)
    assert all("choice_note" in item["evidence"]["additional"] for item in requests)
    assert all(description is None for item in requests for description in item["question"]["criteria"].values())
    assert all("candidates" not in item["evidence"] for item in requests)
    assert all("shared catalogs and scores" in item["question"]["instructions"] for item in requests)
    assert len(requests[0]["evidence"]["sources"]) == 4  # Three Offset IDs share one of these class definitions.
    assert any(item["history_records"] for item in requests)
    return {
        "trials": len(study.trials),
        "best_score": study.best_value,
        "mock_native_decisions": len(requests),
        "architecture_choices": len(architectures),
        "unique_architectures": len({trial.params["root"] for trial in study.trials}),
        "nested_programs": sum(architectures[trial.params["root"]]["root"] == "staged" for trial in study.trials),
        "structured_evidence": True,
        "source_available": all(
            item["evidence"]["sources"][details["source_ref"]]["available"]
            for item in requests
            for details in item["evidence"]["implementations"].values()
        ),
        "unique_sources": len(requests[0]["evidence"]["sources"]),
        "evidence": "uniform mocked probabilities; no semantic performance claim",
    }


def main() -> None:
    """Execute the bounded offline lesson."""
    print(json.dumps(run_example(), indent=2))


if __name__ == "__main__":
    main()
