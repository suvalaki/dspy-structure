"""Compare native decision presentation ensembles without calling any model.

Only the native HTTP boundary is intercepted. A deliberately position-sensitive
response fixture makes the arithmetic visible; it is not evidence of a model's
accuracy. No task model, dataset, credential file or service is needed.
"""

import json
import math
import socket
from unittest.mock import patch

import dspy
import optuna
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse
from dspy.experimental import Choice

from dspy_structure import DecisionSampler, Registry
from dspy_structure.ensemble import (
    BalancedPermutations,
    EnsembleDecisionPredictor,
    EnsembleDecisionSampler,
    MeanLogProbability,
    MeanProbability,
)
from examples.basic import Double, Identity, Transform, dataset, metric

ProgramChoice = Choice[
    ("direct", "One prediction."), ("evidence", "Extract then predict."), ("review", "Predict then review.")
]


class SelectProgram(dspy.Signature):
    """Select the pre-existing program most likely to improve the objective."""

    evidence: str = dspy.InputField(desc="The task and observations available before this choice.")
    selection: ProgramChoice = dspy.OutputField(desc="Most promising complete program.")


def run_example() -> dict:
    """Exercise the real DSPy decision path with synthetic native responses."""
    requests = []
    # These numbers belong only to our fixture. They are not supplied to the
    # predictor as labels or task outcomes. A real native model supplies its own
    # distribution, which need not obey this simple multiplicative model.
    merits = {"direct": 3.0, "evidence": 2.0, "review": 1.0}
    position_weights = (4.0, 2.0, 1.0)

    def stream(transport, request):
        if not request.url.endswith("/v1/systemone"):
            raise RuntimeError("The offline lesson accepts only native decision requests.")
        payload = json.loads(request.body)
        labels = tuple(payload["questions"]["selection"]["criteria"])
        # Give the same candidate a different probability when its position
        # changes. The ensemble must align responses by candidate ID, not slot.
        weights = {label: merits[label] * position_weights[index] for index, label in enumerate(labels)}
        total = sum(weights.values())
        probabilities = {label: weight / total for label, weight in weights.items()}
        requests.append({"order": list(labels), "probabilities": probabilities})
        winner = max(probabilities, key=probabilities.__getitem__)
        response = {
            "model": "jev-latest",
            "answers": {
                "selection": {
                    "type": "choice",
                    "choice": winner,
                    "confidence": probabilities[winner],
                    "probabilities": probabilities,
                }
            },
        }
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(response).encode()]),
            release=lambda consumed: None,
        )

    # This inert credential is used only by the intercepted native request
    # builder. The socket guards fail if anything tries to access a real server.
    with (
        patch.object(StdlibTransport, "stream", stream),
        patch.object(socket.socket, "connect", side_effect=RuntimeError("Offline example forbids networking.")),
        patch.object(socket.socket, "connect_ex", side_effect=RuntimeError("Offline example forbids networking.")),
    ):
        lm = dspy.LM("typesafe:jev-latest", engine="lm15", cache=False, num_retries=0, api_key="offline-example-only")
        try:
            predictor = dspy.Predict(SelectProgram)
            predictor.set_lm(lm)
            result = {}
            for name, aggregation in (
                ("mean_probability", MeanProbability()),
                ("mean_log_probability", MeanLogProbability()),
            ):
                # Three candidates and three balanced members: every candidate
                # occupies every position exactly once. For a large portfolio,
                # a smaller n gives only partial position coverage.
                ensemble = EnsembleDecisionPredictor.from_predictor(
                    predictor,
                    n=3,
                    permutation=BalancedPermutations(seed=0),
                    aggregation=aggregation,
                )
                prediction = ensemble(evidence="Compare the same three pre-existing programs.")
                # This is an ordinary rich native DSPy Choice, with the pooled
                # probabilities aligned to the original semantic labels.
                result[name] = dict(prediction.selection.probabilities)

            # The sampler is interchangeable with DecisionSampler in the same
            # ordinary Optuna objective. Only its configured predictor differs;
            # inherited context middleware still prepares each choice once.
            registry = Registry()
            registry.register(Transform, Identity, id="direct", description="Return x unchanged.")
            registry.register(Transform, Double, id="evidence", description="Return 2*x.")

            @registry.adapter("direct")
            def direct(build):
                return Identity()

            @registry.adapter("evidence")
            def evidence(build):
                return Double()

            sampler = EnsembleDecisionSampler(
                lm=lm, seed=7, n=2, permutation=BalancedPermutations(seed=0), aggregation=MeanProbability()
            )
            assert isinstance(sampler, DecisionSampler)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            evaluator = dspy.Evaluate(devset=dataset(), metric=metric, num_threads=1, display_progress=False)

            def objective(trial):
                # Selection/construction/evaluation are the same as for the
                # single-prediction sampler. The task modules are plain Python;
                # evaluating them makes no task-model calls.
                program = registry.build(Transform, trial)
                return float(evaluator(program).score)

            study.optimize(objective, n_trials=1)
            sampler_result = {
                "trials": len(study.trials),
                "selected_program": study.best_params["root"],
                "score": study.best_value,
                "logical_decision_calls": sampler.decision_calls,
                "member_predictions": 2,
            }
        finally:
            lm.close()

    assert len(requests) == 8  # Six direct members, then two for one Optuna trial.
    assert sampler_result["logical_decision_calls"] == 1
    for offset in (0, 3):
        for label in merits:
            assert sorted(row["order"].index(label) for row in requests[offset : offset + 3]) == [0, 1, 2]
    # Equal-position coverage cancels the fixture's additive *log* position
    # effect under geometric pooling. This is a conditional mathematical result,
    # not a guarantee about real models with content/position interactions.
    assert all(
        math.isclose(result["mean_log_probability"][label], merit / sum(merits.values()), abs_tol=1e-12)
        for label, merit in merits.items()
    )
    return {
        "native_requests_intercepted": len(requests),
        "member_orders": [row["order"] for row in requests[:3]],
        "pooled_probabilities": result,
        "sampler": sampler_result,
        "evidence": "synthetic position bias; no real model or performance measurement",
    }


def main() -> None:
    """Print the bounded offline comparison."""
    print(json.dumps(run_example(), indent=2))


if __name__ == "__main__":
    main()
