"""Explicit decorator registration with automatic nested structural discovery.

Run ``uv run python -m examples.decorated`` in a fresh process. Importing this
application module executes its explicit decorators and adds six classes to the
package registry. It performs no scanning or model calls. The original
``examples.typed_nested`` module remains an isolated explicit-registry example.
One complete reference architecture is enqueued for deterministic demonstration;
this is not a search-performance benchmark.
"""

import argparse
import json

import dspy
import optuna

from dspy_structure import StructuralOptimizer, get_default_registry, register
from examples.typed_nested import FirstToken as BaseFirstToken
from examples.typed_nested import Impl1 as BaseImpl1
from examples.typed_nested import Impl2 as BaseImpl2
from examples.typed_nested import LastToken as BaseLastToken
from examples.typed_nested import Lowercase as BaseLowercase
from examples.typed_nested import Pipeline, PreserveCase, dataset, metric


@register(
    id="decorated-lower",
    description="Strip and lowercase text.",
    init_kwargs={"strip_whitespace": True},
)
class Lowercase(BaseLowercase):
    """Bind required constructor configuration while retaining the native class."""

    def __init__(self, *, strip_whitespace: bool):
        """Configure normalization without creating any registered alternative.

        Args:
            strip_whitespace: Strip surrounding whitespace before lowercasing.
        """
        super().__init__()
        self.strip_whitespace = strip_whitespace

    def forward(self, text: str) -> dspy.Prediction:
        normalized = text.strip() if self.strip_whitespace else text
        return dspy.Prediction(normalized=normalized.lower())


@register(id="decorated-preserve", description="Strip text and preserve case.")
class CasePreserving(PreserveCase):
    """Inherit the alternate normalization implementation."""


@register(id="decorated-first")
class FirstToken(BaseFirstToken):
    """Choose the first token after an automatically selected normalizer."""


@register(id="decorated-last")
class LastToken(BaseLastToken):
    """Choose the last token after an automatically selected normalizer."""


@register(id="decorated-impl1", metadata={"example": "explicit decorator"})
class Impl1(BaseImpl1):
    """Expose the first exact ExtractionSignature alternative."""


@register(id="decorated-impl2")
class Impl2(BaseImpl2):
    """Expose a second extraction alternative with an extra typed child choice."""


def replay_parameters() -> tuple[dict[str, str], dict[str, str]]:
    """Return complete active selections for both decorated conditional branches."""
    return (
        {
            "root.a:extractor": "decorated-impl1",
            "root.a:extractor::decorated-impl1.a:normalizer": "decorated-lower",
        },
        {
            "root.a:extractor": "decorated-impl2",
            "root.a:extractor::decorated-impl2.a:selector": "decorated-last",
            "root.a:extractor::decorated-impl2.a:selector::decorated-last.a:normalizer": "decorated-lower",
        },
    )


def run(*, budget: int = 8, seed: int = 7) -> dict:
    """Compile ordinary typed composites using the already populated singleton.

    Args:
        budget: Positive full-evaluation limit, three metric calls per evaluation.
        seed: Native RandomSampler seed for this new study.

    Returns:
        JSON-compatible registered IDs, replay outputs, native trial parameters,
        score and actual metric calls. Classes register once on normal import;
        repeated run calls do not rerun their decorators.
    """
    student = Pipeline()
    replay_optimizer = StructuralOptimizer(metric=metric, max_full_evals=budget)
    replays = []
    for params in replay_parameters():
        program = replay_optimizer.reconstruct(student, params=params)
        replays.append({"params": params, "output": program(text="ALPHA beta").result})
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed))
    study.enqueue_trial(replay_parameters()[0])
    optimizer = StructuralOptimizer(metric=metric, study=study, max_full_evals=budget)
    winner = optimizer.compile(student, trainset=dataset())
    return {
        "conditions": "explicit decorator import; deterministic offline tasks; complete reference enqueued",
        "registered_ids": [component.id for component in get_default_registry().components],
        "replays": replays,
        "best_score": study.best_value,
        "best_params": study.best_params,
        "output": winner(text="ALPHA beta").result,
        "metric_calls": optimizer.budget.used,
        "trials": [{"params": trial.params, "score": trial.value} for trial in study.trials],
    }


def main() -> None:
    """Run the bounded decorator example; no provider credentials are needed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=8, help="Full validation equivalents, three metrics each.")
    parser.add_argument("--seed", type=int, default=7, help="Native RandomSampler seed.")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(json.dumps(run(budget=args.budget, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
