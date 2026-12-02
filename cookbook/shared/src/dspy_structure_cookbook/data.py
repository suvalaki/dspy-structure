"""Reusable pinned-data loading, seeded partitioning and provenance mechanics.

Dataset repositories, row schemas and task metrics belong to recipe libraries.
Only explicitly calling load_splits() imports the optional datasets dependency.
"""

import hashlib
import json
import random
import string
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import dspy
from pydantic import AfterValidator, StringConstraints

from dspy_structure_cookbook.reporting import DataProvenance, PartitionProvenance, RowProvenance


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must contain a non-whitespace character")
    return value


NonEmptyText = Annotated[str, StringConstraints(strict=True, min_length=1), AfterValidator(_nonblank)]


@dataclass(frozen=True)
class DatasetSpec:
    """An explicit dataset contract supplied by one independently buildable recipe."""

    name: str
    repository: str
    revision: str
    configuration: str | None
    selection_split: str
    test_split: str
    license: str
    convert_row: Callable[[str, int, Mapping[str, Any]], dspy.Example]
    disjoint_contexts: bool = False


def make_example(name, split, index, *, context, question, answer, gold_answers=None):
    """Construct a native example with gold and source identity excluded from inputs."""
    return dspy.Example(
        context=context,
        question=question,
        answer=answer,
        gold_answers=[answer] if gold_answers is None else gold_answers,
        example_id=f"{name}:{split}:{index}",
        source_split=split,
    ).with_inputs("context", "question")


def _load_dataset(repository: str, **kwargs: Any) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Dataset loading requires the cookbook extra: uv sync --extra cookbook") from error
    return load_dataset(repository, **kwargs)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _input_hash(example: dspy.Example) -> str:
    return _digest([" ".join(example.context.casefold().split()), " ".join(example.question.casefold().split())])


def _context_hash(example: dspy.Example) -> str:
    return _digest(" ".join(example.context.casefold().split()))


def _sample(
    task: DatasetSpec,
    dataset: Any,
    split: str,
    size: int,
    rng: random.Random,
    *,
    excluded_inputs: set[str],
    excluded_contexts: set[str],
) -> tuple[list[dspy.Example], PartitionProvenance]:
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    examples: list[dspy.Example] = []
    records: list[RowProvenance] = []
    seen_inputs = set(excluded_inputs)
    for index in indices:
        row = dataset[index]
        if not isinstance(row, Mapping):
            raise ValueError("Dataset rows must be mappings")
        example = task.convert_row(split, index, row)
        input_hash = _input_hash(example)
        if input_hash in seen_inputs or (task.disjoint_contexts and _context_hash(example) in excluded_contexts):
            continue
        seen_inputs.add(input_hash)
        examples.append(example)
        records.append(
            {
                "row_index": index,
                "example_id": example.example_id,
                "input_sha256": input_hash,
                "content_sha256": _digest(
                    {
                        "context": example.context,
                        "question": example.question,
                        "answer": example.answer,
                        "gold_answers": example.gold_answers,
                    }
                ),
            }
        )
        if len(examples) == size:
            return examples, {
                "source_split": split,
                "row_indices": [record["row_index"] for record in records],
                "example_ids": [record["example_id"] for record in records],
                "rows": records,
                "sha256": _digest(records),
            }
    raise ValueError(f"Not enough distinct eligible {task.name} examples in {split} for the requested partition size")


def load_splits(
    task: DatasetSpec | str, *, selection_size: int = 12, test_size: int = 24, seed: int = 7
) -> tuple[list[dspy.Example], list[dspy.Example], DataProvenance]:
    """Load pinned real data and reproducibly separate selection from final test.

    Args:
        task: Explicit recipe-owned dataset contract. Task names remain a compatibility shortcut.
        selection_size: Positive number of examples for architecture selection.
        test_size: Positive number of held-out final evaluation examples.
        seed: Integer seed for deterministic shuffled row sampling.

    Returns:
        Selection examples, held-out examples and JSON-compatible provenance with
        exact split/row identities, SHA256 content hashes and dataset revision.
        Only context and question are marked as model inputs. Shared official
        validation splits are disjoint; recipes may also require disjoint contexts.

    Raises:
        ValueError: The task, sizes, row schema or available disjoint data is invalid.
        RuntimeError: The optional Hugging Face datasets dependency is unavailable.
    """
    if isinstance(task, str):
        from dspy_structure_cookbook.catalog import dataset_for

        task = dataset_for(task)
    if any(type(size) is not int or size <= 0 for size in (selection_size, test_size)):
        raise ValueError("selection_size and test_size must be positive integers")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    datasets = {
        split: _load_dataset(task.repository, name=task.configuration, revision=task.revision, split=split)
        for split in dict.fromkeys((task.selection_split, task.test_split))
    }
    rng = random.Random(seed)
    selection, selection_record = _sample(
        task,
        datasets[task.selection_split],
        task.selection_split,
        selection_size,
        rng,
        excluded_inputs=set(),
        excluded_contexts=set(),
    )
    heldout, heldout_record = _sample(
        task,
        datasets[task.test_split],
        task.test_split,
        test_size,
        rng,
        excluded_inputs={_input_hash(example) for example in selection},
        excluded_contexts={_context_hash(example) for example in selection} if task.disjoint_contexts else set(),
    )
    provenance: DataProvenance = {
        "task": task.name,
        "dataset": task.repository,
        "revision": task.revision,
        "configuration": task.configuration,
        "license": task.license,
        "dataset_card": f"https://huggingface.co/datasets/{task.repository}/blob/{task.revision}/README.md",
        "seed": seed,
        "deduplication": "normalized inputs across partitions; squad additionally uses disjoint normalized contexts",
        "selection": selection_record,
        "test": heldout_record,
    }
    return selection, heldout, provenance


def prediction_answer(prediction: dspy.Prediction) -> str:
    """Read the common answer field without coercing malformed predictions."""
    answer = getattr(prediction, "answer", "")
    return answer if isinstance(answer, str) else ""


def normalize_label(answer: str) -> str:
    """Normalize categorical answer text identically for scoring and feedback."""
    return " ".join(answer.casefold().strip().strip(string.punctuation).split())


def label_accuracy(example: dspy.Example, prediction: dspy.Prediction, trace: Any = None) -> float:
    """Score normalized categorical labels against an explicit gold answer."""
    return float(normalize_label(prediction_answer(prediction)) == example.answer)


def metric_for(name: str) -> Callable[..., float]:
    """Compatibility shortcut; new library callers use their recipe's metric."""
    from dspy_structure_cookbook.catalog import metric_for as lookup_metric

    return lookup_metric(name)


def squad_exact_match(example: dspy.Example, prediction: dspy.Prediction, trace: Any = None) -> float:
    """Compatibility shortcut for the SQuAD recipe's secondary metric."""
    from dspy_structure_cookbook_squad.data import exact_match

    return float(exact_match(example, prediction, trace))
