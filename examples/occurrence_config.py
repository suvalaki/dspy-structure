"""Different constructor settings at automatically discovered native occurrences.

Run in a fresh process: ``uv run python -m examples.occurrence_config``.
Two required-argument implementation classes serve two ordinary native predictors.
One complete reference is enqueued for deterministic demonstration, not a search
performance claim. All task operations are deterministic Python; no LM is used.
"""

import argparse
import json

import dspy
import optuna

from dspy_structure import (
    StructuralOptimizer,
    TypedModule,
    configure,
    constructor_defaults,
    register,
    registry_scope,
)


class ExtractionSignature(dspy.Signature):
    text: str = dspy.InputField()
    tokens: list[str] = dspy.OutputField()


class ReviewSignature(dspy.Signature):
    text: str = dspy.InputField()
    summary_tokens: list[str] = dspy.OutputField()
    detail_tokens: list[str] = dspy.OutputField()


with registry_scope() as PORTFOLIO:

    @register(id="occurrence-prefix")
    class Prefix(TypedModule[ExtractionSignature]):
        """Extract up to the configured number of leading words."""

        def __init__(self, *, limit: int):
            super().__init__()
            self.limit = limit

        def forward(self, text):
            return dspy.Prediction(tokens=text.split()[: self.limit])

    @register(id="occurrence-suffix")
    class Suffix(TypedModule[ExtractionSignature]):
        """Extract up to the configured number of trailing words."""

        def __init__(self, *, limit: int):
            super().__init__()
            self.limit = limit

        def forward(self, text):
            return dspy.Prediction(tokens=text.split()[-self.limit :])


class ReviewDocument(TypedModule[ReviewSignature]):
    """Use the same signature and portfolio with independent local settings."""

    def __init__(self):
        super().__init__()
        with constructor_defaults(init_kwargs={"limit": 2}):
            self.summary = configure(dspy.Predict(ExtractionSignature))
            with constructor_defaults(init_kwargs={"limit": 4}):
                self.detail = configure(dspy.Predict(ExtractionSignature))

    def forward(self, text):
        return dspy.Prediction(
            summary_tokens=self.summary(text=text).tokens,
            detail_tokens=self.detail(text=text).tokens,
        )


def dataset():
    """Return independent gold prefix selections for three fixed documents."""
    return [
        dspy.Example(text="a b c d e", summary_tokens=["a", "b"], detail_tokens=["a", "b", "c", "d"]),
        dspy.Example(
            text="red green blue black white",
            summary_tokens=["red", "green"],
            detail_tokens=["red", "green", "blue", "black"],
        ),
        dspy.Example(
            text="one two three four five", summary_tokens=["one", "two"], detail_tokens=["one", "two", "three", "four"]
        ),
    ]


def metric(example, prediction):
    """Require both constructor-specific outputs to match the gold example."""
    return float(
        example.summary_tokens == prediction.summary_tokens and example.detail_tokens == prediction.detail_tokens
    )


def run(*, budget: int = 4, seed: int = 7) -> dict:
    """Optimize implementation identity while preserving both local limits.

    Args:
        budget: Positive validation-set equivalents, three metric calls each.
        seed: Native RandomSampler seed for further trials after the reference.

    Returns:
        JSON-compatible study scores, configurations, replay and predictions.
    """
    data = [item.with_inputs("text") for item in dataset()]
    student = ReviewDocument()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed))
    study.enqueue_trial({"root.a:summary": "occurrence-prefix", "root.a:detail": "occurrence-prefix"})
    with registry_scope(PORTFOLIO):
        optimizer = StructuralOptimizer(metric=metric, study=study, max_full_evals=budget)
    winner = optimizer.compile(student, valset=data)
    replayed = optimizer.reconstruct(student, params=study.best_params)
    text = "a b c d e"
    return {
        "conditions": "ordinary native predictors; scoped defaults captured; one reference enqueued; no LM",
        "best_score": study.best_value,
        "best_params": study.best_params,
        "limits": {"summary": winner.summary.limit, "detail": winner.detail.limit},
        "prediction": winner(text=text).toDict(),
        "replay_matches": winner(text=text).toDict() == replayed(text=text).toDict(),
        "separate_instances": winner.summary is not winner.detail,
        "metric_calls": optimizer.budget.used,
        "trials": [{"params": trial.params, "score": trial.value} for trial in study.trials],
    }


def main() -> None:
    """Run a bounded offline constructor-configuration example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(json.dumps(run(budget=args.budget, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
