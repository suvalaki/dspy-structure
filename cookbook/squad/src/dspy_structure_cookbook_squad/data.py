"""SQuAD's pinned source, span answers and official-style F1/exact-match metrics.

Normalization follows the official SQuAD-explorer evaluation script:
https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py
"""

import re
import string
from collections import Counter
from typing import Annotated

from pydantic import BaseModel, Field

from dspy_structure_cookbook.data import DatasetSpec, NonEmptyText, make_example, prediction_answer


class Answers(BaseModel):
    """One or more nonempty accepted answer spans."""

    text: Annotated[list[NonEmptyText], Field(min_length=1)]


class Row(BaseModel):
    """Source passage/question and accepted spans, without exposing gold as inputs."""

    context: NonEmptyText
    question: NonEmptyText
    answers: Answers


def convert_row(split, index, row):
    """Validate accepted answers while preserving their order and native input keys."""
    parsed = Row.model_validate(row)
    return make_example(
        "squad",
        split,
        index,
        context=parsed.context,
        question=parsed.question,
        answer=parsed.answers.text[0],
        gold_answers=parsed.answers.text,
    )


def normalize(value: str) -> str:
    """Apply official lowercase, punctuation/article removal and whitespace folding."""
    without_punctuation = "".join(character for character in value.lower() if character not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", without_punctuation).split())


def token_f1(answer: str, gold: str) -> float:
    """Score token multiplicities using the standard harmonic precision/recall mean."""
    predicted, expected = normalize(answer).split(), normalize(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def exact_match(example, prediction, trace=None):
    """Return maximum normalized exact match across accepted gold answers."""
    answer = normalize(prediction_answer(prediction))
    return float(any(answer == normalize(gold) for gold in example.gold_answers))


def metric(example, prediction, trace=None):
    """Return maximum token F1 across accepted gold answers, from zero to one."""
    return max((token_f1(prediction_answer(prediction), gold) for gold in example.gold_answers), default=0.0)


DATASET = DatasetSpec(
    name="squad",
    repository="rajpurkar/squad",
    revision="7b6d24c440a36b6815f21b70d25016731768db1f",
    configuration="plain_text",
    selection_split="validation",
    test_split="validation",
    license="cc-by-sa-4.0",
    convert_row=convert_row,
    disjoint_contexts=True,
)


def load_splits(**kwargs):
    """Load pinned partitions with additional passage separation between partitions."""
    from dspy_structure_cookbook.data import load_splits as load

    return load(DATASET, **kwargs)
