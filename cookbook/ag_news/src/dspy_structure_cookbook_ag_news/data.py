"""AG News's pinned source, validated row schema and categorical metric."""

from typing import Annotated

from pydantic import BaseModel, Field, StrictInt

from dspy_structure_cookbook.data import DatasetSpec, NonEmptyText, label_accuracy, make_example

LABELS = ("world", "sports", "business", "science_technology")
QUESTION = "Classify the news topic. Answer exactly world, sports, business, or science_technology."


class Row(BaseModel):
    """Source article and strict four-way gold label."""

    text: NonEmptyText
    label: Annotated[StrictInt, Field(ge=0, lt=len(LABELS))]


def convert_row(split, index, row):
    """Validate an article and keep its gold category outside model inputs."""
    parsed = Row.model_validate(row)
    return make_example("ag_news", split, index, context=parsed.text, question=QUESTION, answer=LABELS[parsed.label])


metric = label_accuracy
DATASET = DatasetSpec(
    name="ag_news",
    repository="fancyzhx/ag_news",
    revision="eb185aade064a813bc0b7f42de02595523103ca4",
    configuration=None,
    selection_split="train",
    test_split="test",
    license="unknown",
    convert_row=convert_row,
)


def load_splits(**kwargs):
    """Load this recipe's pinned disjoint partitions explicitly."""
    from dspy_structure_cookbook.data import load_splits as load

    return load(DATASET, **kwargs)
