"""Explicit local HotpotQA loading, seeded splits and official evaluation metrics.

The metric definitions follow the dataset authors' evaluator:
https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py
Nothing in this module downloads data or opens a file until ``load_data`` runs.
"""

import hashlib
import json
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, cast

import dspy
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from dspy_structure_cookbook.data import NonEmptyText

QuestionType = Literal["bridge", "comparison"]
SentenceIndex = Annotated[int, Field(strict=True, ge=0)]
SupportingFacts = list[tuple[NonEmptyText, SentenceIndex]]
# Prediction shape is separate from gold validity: even an empty title is a
# well-shaped wrong reference and remains a false positive in official scoring.
PredictedFacts = list[tuple[str, SentenceIndex]]
Context = list[tuple[NonEmptyText, Annotated[list[str], Field(min_length=1)]]]
UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Row(BaseModel):
    """One official row; gold and source metadata never become predictor inputs.

    Additional official fields, such as difficulty level, are ignored. Small
    offline fixtures may contain fewer than the official ten paragraphs.
    """

    model_config = ConfigDict(frozen=True)

    example_id: NonEmptyText = Field(alias="_id")
    question: NonEmptyText
    answer: NonEmptyText
    context: Annotated[Context, Field(min_length=1)]
    supporting_facts: Annotated[SupportingFacts, Field(min_length=1)]
    question_type: QuestionType = Field(alias="type")

    @model_validator(mode="after")
    def valid_references(self):
        """Require unambiguous paragraph titles and valid gold sentence IDs."""
        paragraphs = dict(self.context)
        if len(paragraphs) != len(self.context):
            raise ValueError("HotpotQA paragraph titles must be unique within a question")
        for title, sentence_id in self.supporting_facts:
            if title not in paragraphs or sentence_id >= len(paragraphs[title]):
                raise ValueError("A supporting fact must refer to a supplied context sentence")
        return self

    def example(self) -> dspy.Example:
        """Return a fresh native example whose only inputs are question/context."""
        return cast(
            dspy.Example,
            dspy.Example(
                question=self.question,
                context=[(title, list(sentences)) for title, sentences in self.context],
                answer=self.answer,
                supporting_facts=list(self.supporting_facts),
                example_id=self.example_id,
                question_type=self.question_type,
            ).with_inputs("question", "context"),
        )


class DataIdentity(BaseModel):
    """Exact data lineage for one seed, recorded outside task/decision inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_seed: int
    dataset_sha256: str
    eligible_rows: int
    selection_ids: tuple[str, ...]
    heldout_ids: tuple[str, ...]
    selection_sha256: str
    heldout_sha256: str


@dataclass(frozen=True)
class DataSplit:
    """One paired selection/assessment split, reused by all sampler policies."""

    selection: tuple[dspy.Example, ...]
    heldout: tuple[dspy.Example, ...]
    identity: DataIdentity


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _input_key(row: Row) -> str:
    # Equal model inputs must not appear on both sides under different IDs.
    return _digest([" ".join(row.question.casefold().split()), row.context])


def _allocation(groups: dict[QuestionType, list[Row]], size: int) -> dict[QuestionType, int]:
    """Use proportional largest remainders, with stable ties and exact sizes."""
    total = sum(len(rows) for rows in groups.values())
    counts = {kind: size * len(rows) // total for kind, rows in groups.items()}
    order = sorted(groups, key=lambda kind: (-(size * len(groups[kind]) % total), kind))
    for kind in order[: size - sum(counts.values())]:
        counts[kind] += 1
    return counts


def load_data(path: Path, *, selection_size: int, test_size: int, seed: int) -> DataSplit:
    """Read an explicit official-format JSON file and split it reproducibly.

    Rows are stratified proportionally by bridge/comparison type. Seed changes
    membership and ordering; the same seed and file reproduce both partitions.
    All three policies must reuse this returned pair. Gold supporting facts and
    answers are used only by evaluation, never as construction or model inputs.
    """
    if any(type(size) is not int or size <= 0 for size in (selection_size, test_size)):
        raise ValueError("Selection and heldout sizes must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Data seed must be an unsigned32-bit integer")
    payload = path.read_bytes()
    rows = TypeAdapter(list[Row]).validate_json(payload)
    ids = [row.example_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("HotpotQA example IDs must be unique")
    inputs = [_input_key(row) for row in rows]
    if len(set(inputs)) != len(inputs):
        raise ValueError("HotpotQA rows must not duplicate model inputs under different IDs")
    if len(rows) < selection_size + test_size:
        raise ValueError("Not enough distinct HotpotQA rows for disjoint selection/heldout partitions")
    groups: dict[QuestionType, list[Row]] = {"bridge": [], "comparison": []}
    for row in sorted(rows, key=lambda row: row.example_id):
        groups[row.question_type].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    counts = _allocation(groups, selection_size)
    selection_rows: list[Row] = []
    for kind, group in groups.items():
        selection_rows.extend(group[: counts[kind]])
        groups[kind] = group[counts[kind] :]
    counts = _allocation(groups, test_size)
    heldout_rows = [row for kind, group in groups.items() for row in group[: counts[kind]]]
    rng.shuffle(selection_rows)
    rng.shuffle(heldout_rows)
    return DataSplit(
        selection=tuple(row.example() for row in selection_rows),
        heldout=tuple(row.example() for row in heldout_rows),
        identity=DataIdentity(
            data_seed=seed,
            dataset_sha256=hashlib.sha256(payload).hexdigest(),
            eligible_rows=len(rows),
            selection_ids=tuple(row.example_id for row in selection_rows),
            heldout_ids=tuple(row.example_id for row in heldout_rows),
            selection_sha256=_digest([row.model_dump(mode="json") for row in selection_rows]),
            heldout_sha256=_digest([row.model_dump(mode="json") for row in heldout_rows]),
        ),
    )


class Scores(BaseModel):
    """Official per-question metrics, all fractions between zero and one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer_em: UnitScore
    answer_f1: UnitScore
    answer_precision: UnitScore
    answer_recall: UnitScore
    supporting_em: UnitScore
    supporting_f1: UnitScore
    supporting_precision: UnitScore
    supporting_recall: UnitScore
    joint_em: UnitScore
    joint_f1: UnitScore
    joint_precision: UnitScore
    joint_recall: UnitScore


def normalize(answer: str) -> str:
    """Apply the authors' lowercase, punctuation, article and whitespace rules."""
    text = "".join(character for character in answer.lower() if character not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _harmonic(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _answer_scores(answer: str, gold: str) -> tuple[float, float, float, float]:
    predicted, expected = normalize(answer), normalize(gold)
    em = float(predicted == expected)
    if predicted != expected and ({predicted, expected} & {"yes", "no", "noanswer"}):
        return em, 0.0, 0.0, 0.0
    predicted_tokens, expected_tokens = predicted.split(), expected.split()
    overlap = sum((Counter(predicted_tokens) & Counter(expected_tokens)).values())
    if not overlap:
        # The official evaluator gives empty/empty EM=1 but F1=0.
        return em, 0.0, 0.0, 0.0
    precision, recall = overlap / len(predicted_tokens), overlap / len(expected_tokens)
    return em, _harmonic(precision, recall), precision, recall


def metric(example: dspy.Example, prediction: dspy.Prediction, trace: object = None) -> float:
    """Native DSPy objective: official answer F1 as a fraction, never a percent."""
    from dspy_structure_cookbook_hotpotqa.error_policy import FailedPrediction

    if isinstance(prediction, FailedPrediction):
        return prediction.failure_score
    answer = getattr(prediction, "answer", "")
    if not isinstance(answer, str):
        raise ValueError("A HotpotQA prediction answer must be a string")
    return _answer_scores(answer, example.answer)[1]


def scores(example: dspy.Example, prediction: dspy.Prediction) -> Scores:
    """Score an already produced prediction without making any model requests.

    Supporting-fact duplicates are ignored, as in the official set-based
    evaluator. Invalid sentence references remain false positives; gold
    references were validated when the dataset was read.
    """
    answer = getattr(prediction, "answer", "")
    if not isinstance(answer, str):
        raise ValueError("A HotpotQA prediction answer must be a string")
    from dspy_structure_cookbook_hotpotqa.error_policy import FailedPrediction

    if isinstance(prediction, FailedPrediction):
        return Scores(
            answer_f1=prediction.failure_score,
            answer_em=0,
            answer_precision=0,
            answer_recall=0,
            supporting_em=0,
            supporting_f1=0,
            supporting_precision=0,
            supporting_recall=0,
            joint_em=0,
            joint_f1=0,
            joint_precision=0,
            joint_recall=0,
        )
    predicted = set(TypeAdapter(PredictedFacts).validate_python(getattr(prediction, "supporting_facts", [])))
    gold = set(example.supporting_facts)
    overlap = len(predicted & gold)
    supporting_precision = overlap / len(predicted) if predicted else 0.0
    supporting_recall = overlap / len(gold) if gold else 0.0
    answer_em, answer_f1, answer_precision, answer_recall = _answer_scores(answer, example.answer)
    joint_precision, joint_recall = answer_precision * supporting_precision, answer_recall * supporting_recall
    supporting_em = float(predicted == gold)
    return Scores(
        answer_em=answer_em,
        answer_f1=answer_f1,
        answer_precision=answer_precision,
        answer_recall=answer_recall,
        supporting_em=supporting_em,
        supporting_f1=_harmonic(supporting_precision, supporting_recall),
        supporting_precision=supporting_precision,
        supporting_recall=supporting_recall,
        joint_em=answer_em * supporting_em,
        joint_f1=_harmonic(joint_precision, joint_recall),
        joint_precision=joint_precision,
        joint_recall=joint_recall,
    )
