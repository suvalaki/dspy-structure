"""BoolQ's pinned source, strict boolean schema and yes/no metric."""

from pydantic import BaseModel, StrictBool

from dspy_structure_cookbook.data import DatasetSpec, NonEmptyText, label_accuracy, make_example


class Row(BaseModel):
    """Source passage/question and a boolean gold label, without coercion."""

    passage: NonEmptyText
    question: NonEmptyText
    answer: StrictBool


def convert_row(split, index, row):
    """Keep gold out of passage/question inputs, mapping booleans to yes/no."""
    parsed = Row.model_validate(row)
    return make_example(
        "boolq", split, index, context=parsed.passage, question=parsed.question, answer="yes" if parsed.answer else "no"
    )


metric = label_accuracy
DATASET = DatasetSpec(
    name="boolq",
    repository="google/boolq",
    revision="35b264d03638db9f4ce671b711558bf7ff0f80d5",
    configuration=None,
    selection_split="validation",
    test_split="validation",
    license="cc-by-sa-3.0",
    convert_row=convert_row,
)


def load_splits(**kwargs):
    """Load this recipe's pinned disjoint partitions explicitly."""
    from dspy_structure_cookbook.data import load_splits as load

    return load(DATASET, **kwargs)
