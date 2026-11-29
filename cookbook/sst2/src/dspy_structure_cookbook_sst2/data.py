"""SST-2's pinned source, validated row schema and categorical metric."""

from typing import Annotated

from pydantic import BaseModel, Field, StrictInt

from dspy_structure_cookbook.data import DatasetSpec, NonEmptyText, label_accuracy, make_example

LABELS = ("negative", "positive")
QUESTION = "Classify sentiment. Answer exactly negative or positive."


class Row(BaseModel):
    """Only source fields used by this recipe; other dataset metadata is ignored."""

    sentence: NonEmptyText
    label: Annotated[StrictInt, Field(ge=0, lt=len(LABELS))]


def convert_row(split, index, row):
    """Validate gold labels strictly and expose only review/request model inputs."""
    parsed = Row.model_validate(row)
    return make_example("sst2", split, index, context=parsed.sentence, question=QUESTION, answer=LABELS[parsed.label])


metric = label_accuracy
DATASET = DatasetSpec(
    name="sst2",
    repository="stanfordnlp/sst2",
    revision="8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    configuration=None,
    selection_split="validation",
    test_split="validation",
    license="unknown",
    convert_row=convert_row,
)


def load_splits(**kwargs):
    """Load this recipe's pinned disjoint partitions explicitly."""
    from dspy_structure_cookbook.data import load_splits as load

    return load(DATASET, **kwargs)
