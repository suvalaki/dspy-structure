"""Discover conditional choices inside nominally typed native DSPy composites.

Run ``uv run python -m examples.typed_nested`` from the repository root.
All selected task implementations are deterministic Python modules. No task or
decision LM is configured, and no provider request is needed. One complete
reference architecture is explicitly enqueued; this is an API demonstration,
not a search-performance benchmark.
"""

import argparse
import json

import dspy
import optuna

from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule


class PipelineSignature(dspy.Signature):
    """Render an extracted token as a pipeline result."""

    text: str = dspy.InputField()
    result: str = dspy.OutputField()


class ExtractionSignature(dspy.Signature):
    """Extract one token from text."""

    text: str = dspy.InputField()
    token: str = dspy.OutputField()


class TokenSignature(dspy.Signature):
    """Select one token after normalization."""

    text: str = dspy.InputField()
    token: str = dspy.OutputField()


class NormalizationSignature(dspy.Signature):
    """Normalize text before token selection."""

    text: str = dspy.InputField()
    normalized: str = dspy.OutputField()


class Lowercase(TypedModule[NormalizationSignature]):
    """Strip whitespace and lowercase the text."""

    def forward(self, text: str) -> dspy.Prediction:
        return dspy.Prediction(normalized=text.strip().lower())


class PreserveCase(TypedModule[NormalizationSignature]):
    """Strip surrounding whitespace while preserving case."""

    def forward(self, text: str) -> dspy.Prediction:
        return dspy.Prediction(normalized=text.strip())


class FirstToken(TypedModule[TokenSignature]):
    """Choose the first token using an automatically discovered normalizer."""

    def __init__(self, callbacks=None):
        """Initialize an ordinary native predictor.

        Args:
            callbacks: Optional native DSPy callbacks, forwarded to Module.
        """
        super().__init__(callbacks=callbacks)
        self.normalizer = dspy.Predict(NormalizationSignature)

    def forward(self, text: str) -> dspy.Prediction:
        words = self.normalizer(text=text).normalized.split()
        return dspy.Prediction(token=words[0] if words else "")


class LastToken(TypedModule[TokenSignature]):
    """Choose the last token using an automatically discovered normalizer."""

    def __init__(self, callbacks=None):
        """Initialize an ordinary native predictor.

        Args:
            callbacks: Optional native DSPy callbacks, forwarded to Module.
        """
        super().__init__(callbacks=callbacks)
        self.normalizer = dspy.Predict(NormalizationSignature)

    def forward(self, text: str) -> dspy.Prediction:
        words = self.normalizer(text=text).normalized.split()
        return dspy.Prediction(token=words[-1] if words else "")


class Impl1(TypedModule[ExtractionSignature]):
    """Extract directly after one native normalizer choice."""

    def __init__(self, callbacks=None):
        """Create a native child predictor without instantiating alternatives.

        Args:
            callbacks: Optional native DSPy callbacks, forwarded to Module.
        """
        super().__init__(callbacks=callbacks)
        self.normalizer = dspy.Predict(NormalizationSignature)

    def forward(self, text: str) -> dspy.Prediction:
        words = self.normalizer(text=text).normalized.split()
        return dspy.Prediction(token=words[0] if words else "")


class Impl2(TypedModule[ExtractionSignature]):
    """Delegate to a typed token-selection choice with its own native child."""

    def __init__(self, callbacks=None):
        """Create a typed child, whose registered portfolio is discovered later.

        Args:
            callbacks: Optional native DSPy callbacks, forwarded to Module.
        """
        super().__init__(callbacks=callbacks)
        self.selector = FirstToken()

    def forward(self, text: str) -> dspy.Prediction:
        return self.selector(text=text)


class Pipeline(TypedModule[PipelineSignature]):
    """Keep an unregistered outer contract and optimize eligible descendants."""

    def __init__(self, callbacks=None):
        """Create the original ordinary typed application hierarchy.

        Args:
            callbacks: Optional native DSPy callbacks, forwarded to Module.
        """
        super().__init__(callbacks=callbacks)
        self.extractor = Impl1()

    def forward(self, text: str) -> dspy.Prediction:
        token = self.extractor(text=text).token
        return dspy.Prediction(result=token)


def make_registry() -> ComponentRegistry:
    """Register three fixed portfolios; PipelineSignature stays unregistered."""
    registry = ComponentRegistry()
    registry.register(ExtractionSignature, Impl1, id="impl1")
    registry.register(ExtractionSignature, Impl2, id="impl2")
    registry.register(TokenSignature, FirstToken, id="first")
    registry.register(TokenSignature, LastToken, id="last")
    registry.register(NormalizationSignature, Lowercase, id="lower")
    registry.register(NormalizationSignature, PreserveCase, id="preserve")
    return registry


def dataset() -> list[dspy.Example]:
    """Return three deterministic whole-pipeline selection examples."""
    return [
        dspy.Example(text="ALPHA beta", result="alpha").with_inputs("text"),
        dspy.Example(text="BLUE sky", result="blue").with_inputs("text"),
        dspy.Example(text="RED moon", result="red").with_inputs("text"),
    ]


def metric(example, prediction, trace=None) -> float:
    """Score the final native Prediction using DSPy's ordinary metric shape."""
    return float(example.result == prediction.result)


def replay_parameters() -> tuple[dict[str, str], dict[str, str]]:
    """Return one complete architecture for each conditional extraction branch."""
    return (
        {
            "root.a:extractor": "impl1",
            "root.a:extractor::impl1.a:normalizer": "lower",
        },
        {
            "root.a:extractor": "impl2",
            "root.a:extractor::impl2.a:selector": "last",
            "root.a:extractor::impl2.a:selector::last.a:normalizer": "lower",
        },
    )


def run(*, budget: int = 8, seed: int = 7) -> dict:
    """Replay both branches, then compile the same ordinary typed student.

    Args:
        budget: Positive full-evaluation limit; each evaluation has three metrics.
        seed: Native RandomSampler seed, independent of deterministic task code.

    Returns:
        JSON-compatible replay outputs, actual native trial parameters and scores,
        and the winning program's output. The first replay is explicitly
        enqueued as a complete reference architecture before search.
    """
    registry = make_registry()
    replay_optimizer = StructuralOptimizer(registry=registry, metric=metric, max_full_evals=budget)
    student = Pipeline()
    replayed = []
    for params in replay_parameters():
        program = replay_optimizer.reconstruct(student, params=params)
        replayed.append({"params": params, "output": program(text="ALPHA beta").result})
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed))
    study.enqueue_trial(replay_parameters()[0])
    optimizer = StructuralOptimizer(registry=registry, metric=metric, study=study, max_full_evals=budget)
    winner = optimizer.compile(student, trainset=dataset())
    return {
        "conditions": "deterministic offline task; first complete reference architecture enqueued",
        "replays": replayed,
        "best_score": study.best_value,
        "best_params": study.best_params,
        "output": winner(text="ALPHA beta").result,
        "metric_calls": optimizer.budget.used,
        "trials": [{"params": trial.params, "score": trial.value} for trial in study.trials],
    }


def main() -> None:
    """Execute the bounded offline typed-composition example CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=8, help="Full validation-set equivalents, three metrics each.")
    parser.add_argument("--seed", type=int, default=7, help="Native RandomSampler seed.")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(json.dumps(run(budget=args.budget, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
