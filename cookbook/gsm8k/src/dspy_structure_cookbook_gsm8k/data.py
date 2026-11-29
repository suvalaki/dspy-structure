"""GSM8K's pinned source, finite numeric gold parsing and numeric exact match."""

import re
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel

from dspy_structure_cookbook.data import DatasetSpec, NonEmptyText, make_example, prediction_answer

_NUMBER = re.compile(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


class Row(BaseModel):
    """Source question and private worked solution; only the question is an input."""

    question: NonEmptyText
    answer: NonEmptyText


def numeric_answer(value: str) -> Decimal | None:
    """Parse a complete finite numeric answer; never evaluate generated expressions."""
    numeric = value.rsplit("####", 1)[-1].strip()
    if _NUMBER.fullmatch(numeric) is None:
        return None
    try:
        number = Decimal(numeric.replace(",", ""))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def convert_row(split, index, row):
    """Extract the final numeric gold while keeping the worked solution private."""
    parsed = Row.model_validate(row)
    number = numeric_answer(parsed.answer) if "####" in parsed.answer else None
    if number is None:
        raise ValueError("Invalid gsm8k gold answer: expected #### followed by a finite number")
    answer = format(number, "f")
    if "." in answer:
        answer = answer.rstrip("0").rstrip(".")
    if number == 0:
        answer = "0"
    return make_example("gsm8k", split, index, context="", question=parsed.question, answer=answer)


def metric(example, prediction, trace=None):
    """Return exact numeric equivalence, accepting formatting but no prose."""
    number = numeric_answer(prediction_answer(prediction))
    return float(number is not None and number == numeric_answer(example.answer))


DATASET = DatasetSpec(
    name="gsm8k",
    repository="openai/gsm8k",
    revision="740312add88f781978c0658806c59bc2815b9866",
    configuration="main",
    selection_split="train",
    test_split="test",
    license="mit",
    convert_row=convert_row,
)


def load_splits(**kwargs):
    """Load this recipe's pinned disjoint partitions explicitly."""
    from dspy_structure_cookbook.data import load_splits as load

    return load(DATASET, **kwargs)
