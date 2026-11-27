"""Pinned Hugging Face data, disjoint sampling and deterministic task metrics.

Only explicitly calling load_splits() imports the optional datasets dependency.
SQuAD normalization follows the official SQuAD-explorer evaluation script:
https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py
"""

import hashlib
import json
import random
import re
import string
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import dspy


@dataclass(frozen=True)
class TaskSpec:
    repository: str
    revision: str
    configuration: str | None
    selection_split: str
    test_split: str
    license: str


TASKS = {
    "sst2": TaskSpec(
        "stanfordnlp/sst2", "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb", None, "validation", "validation", "unknown"
    ),
    "ag_news": TaskSpec(
        "fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4", None, "train", "test", "unknown"
    ),
    "boolq": TaskSpec(
        "google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5", None, "validation", "validation", "cc-by-sa-3.0"
    ),
    "gsm8k": TaskSpec("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", "train", "test", "mit"),
    "squad": TaskSpec(
        "rajpurkar/squad",
        "7b6d24c440a36b6815f21b70d25016731768db1f",
        "plain_text",
        "validation",
        "validation",
        "cc-by-sa-4.0",
    ),
}
_LABELS = {"sst2": ("negative", "positive"), "ag_news": ("world", "sports", "business", "science_technology")}
_QUESTIONS = {
    "sst2": "Classify sentiment. Answer exactly negative or positive.",
    "ag_news": "Classify the news topic. Answer exactly world, sports, business, or science_technology.",
}
_NUMBER = re.compile(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _task(name: str) -> TaskSpec:
    if name not in TASKS:
        raise ValueError(f"Unknown cookbook task: {name!r}; choose one of {', '.join(TASKS)}")
    return TASKS[name]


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


def _text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dataset row requires a nonempty string field {key!r}")
    return value


def _numeric_answer(value: str) -> Decimal | None:
    numeric = value.rsplit("####", 1)[-1].strip()
    if _NUMBER.fullmatch(numeric) is None:
        return None
    try:
        number = Decimal(numeric.replace(",", ""))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _example(name: str, split: str, index: int, row: Mapping[str, Any]) -> dspy.Example:
    if not isinstance(row, Mapping):
        raise ValueError("Dataset rows must be mappings")
    if name in _LABELS:
        label = row.get("label")
        if type(label) is not int or label not in range(len(_LABELS[name])):
            raise ValueError(f"Invalid {name} label in dataset row")
        context = _text(row, "sentence" if name == "sst2" else "text")
        question, answer = _QUESTIONS[name], _LABELS[name][label]
        gold_answers = [answer]
    elif name == "boolq":
        label = row.get("answer")
        if type(label) is not bool:
            raise ValueError("Invalid boolq answer: expected a boolean label")
        context, question = _text(row, "passage"), _text(row, "question")
        answer = "yes" if label else "no"
        gold_answers = [answer]
    elif name == "gsm8k":
        context, question = "", _text(row, "question")
        solution = _text(row, "answer")
        number = _numeric_answer(solution) if "####" in solution else None
        if number is None:
            raise ValueError("Invalid gsm8k gold answer: expected #### followed by a finite number")
        answer = format(number, "f")
        if "." in answer:
            answer = answer.rstrip("0").rstrip(".")
        if number == 0:
            answer = "0"
        gold_answers = [answer]
    else:
        context, question = _text(row, "context"), _text(row, "question")
        answers = row.get("answers")
        gold_answers = answers.get("text") if isinstance(answers, Mapping) else None
        if (
            not isinstance(gold_answers, (list, tuple))
            or not gold_answers
            or any(not isinstance(value, str) or not value.strip() for value in gold_answers)
        ):
            raise ValueError("Invalid squad answers: expected nonempty answer strings")
        gold_answers = list(gold_answers)
        answer = gold_answers[0]
    return dspy.Example(
        context=context,
        question=question,
        answer=answer,
        gold_answers=gold_answers,
        example_id=f"{name}:{split}:{index}",
        source_split=split,
    ).with_inputs("context", "question")


def _input_hash(example: dspy.Example) -> str:
    return _digest([" ".join(example.context.casefold().split()), " ".join(example.question.casefold().split())])


def _context_hash(example: dspy.Example) -> str:
    return _digest(" ".join(example.context.casefold().split()))


def _sample(
    name: str,
    dataset: Any,
    split: str,
    size: int,
    rng: random.Random,
    *,
    excluded_inputs: set[str],
    excluded_contexts: set[str],
) -> tuple[list[dspy.Example], dict[str, Any]]:
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    examples, records = [], []
    seen_inputs = set(excluded_inputs)
    for index in indices:
        example = _example(name, split, index, dataset[index])
        input_hash = _input_hash(example)
        if input_hash in seen_inputs or (name == "squad" and _context_hash(example) in excluded_contexts):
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
    raise ValueError(f"Not enough distinct eligible {name} examples in {split} for the requested partition size")


def load_splits(
    name: str, *, selection_size: int = 12, test_size: int = 24, seed: int = 7
) -> tuple[list[dspy.Example], list[dspy.Example], dict[str, Any]]:
    """Load pinned real data and reproducibly separate selection from final test.

    Args:
        name: One of sst2, ag_news, boolq, gsm8k or squad.
        selection_size: Positive number of examples for architecture selection.
        test_size: Positive number of held-out final evaluation examples.
        seed: Integer seed for deterministic shuffled row sampling.

    Returns:
        Selection examples, held-out examples and JSON-compatible provenance with
        exact split/row identities, SHA256 content hashes and dataset revision.
        Only context and question are marked as model inputs. Shared official
        validation splits are disjoint; SQuAD passages are disjoint as well.

    Raises:
        ValueError: The task, sizes, row schema or available disjoint data is invalid.
        RuntimeError: The optional Hugging Face datasets dependency is unavailable.
    """
    task = _task(name)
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
        name,
        datasets[task.selection_split],
        task.selection_split,
        selection_size,
        rng,
        excluded_inputs=set(),
        excluded_contexts=set(),
    )
    heldout, heldout_record = _sample(
        name,
        datasets[task.test_split],
        task.test_split,
        test_size,
        rng,
        excluded_inputs={_input_hash(example) for example in selection},
        excluded_contexts={_context_hash(example) for example in selection} if name == "squad" else set(),
    )
    provenance = {
        "task": name,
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


def _prediction_answer(prediction: dspy.Prediction) -> str:
    answer = getattr(prediction, "answer", "")
    return answer if isinstance(answer, str) else ""


def _normalize_squad(value: str) -> str:
    without_punctuation = "".join(character for character in value.lower() if character not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", without_punctuation).split())


def _token_f1(answer: str, gold: str) -> float:
    predicted, expected = _normalize_squad(answer).split(), _normalize_squad(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def squad_exact_match(example: dspy.Example, prediction: dspy.Prediction, trace: Any = None) -> float:
    """Return official-style normalized maximum exact match across gold answers."""
    answer = _normalize_squad(_prediction_answer(prediction))
    return float(any(answer == _normalize_squad(gold) for gold in example.gold_answers))


def metric_for(name: str) -> Callable[..., float]:
    """Return the deterministic native DSPy task metric, scaled from zero to one."""
    _task(name)

    def metric(example: dspy.Example, prediction: dspy.Prediction, trace: Any = None) -> float:
        answer = _prediction_answer(prediction)
        if name == "squad":
            return max((_token_f1(answer, gold) for gold in example.gold_answers), default=0.0)
        if name == "gsm8k":
            number = _numeric_answer(answer)
            return float(number is not None and number == _numeric_answer(example.answer))
        normalized = " ".join(answer.casefold().strip().strip(string.punctuation).split())
        return float(normalized == example.answer)

    return metric
