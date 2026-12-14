"""Lazy, balanced per-seed splits of an explicitly supplied cached AG News pool."""

import hashlib
import random
from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import dspy
from pydantic import BaseModel, ConfigDict, model_validator

from dspy_structure_cookbook.data import NonEmptyText
from dspy_structure_cookbook.reporting import JSONValue
from dspy_structure_cookbook_ag_news.data import LABELS

Label = Literal["world", "sports", "business", "science_technology"]
DataLoader = Callable[..., tuple[list[dspy.Example], list[dspy.Example], dict[str, JSONValue]]]


class _CachedRow(BaseModel):
    """Known cached fields; only context/question become model inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    context: NonEmptyText
    question: NonEmptyText
    answer: Label
    example_id: NonEmptyText
    gold_answers: list[Label] | None = None
    source_split: NonEmptyText | None = None

    @model_validator(mode="after")
    def consistent_gold(self):
        if self.gold_answers is not None and self.gold_answers != [self.answer]:
            raise ValueError("Cached AG News gold_answers must match the canonical answer")
        return self

    def example(self) -> dspy.Example:
        values = self.model_dump(exclude_none=True)
        values.setdefault("gold_answers", [self.answer])
        return cast(dspy.Example, dspy.Example(**values).with_inputs("context", "question"))


class _Partition(BaseModel):
    rows: list[_CachedRow]


class _Partitions(BaseModel):
    # Deliberately declare only these two eligible partitions. Calibration is
    # neither validated as an eligible row nor copied into the sampling pool.
    selection: _Partition
    heldout: _Partition


class _FrozenData(BaseModel):
    partitions: _Partitions


def _read_pool(path: Path) -> tuple[tuple[_CachedRow, ...], str]:
    payload = path.read_bytes()
    frozen = _FrozenData.model_validate_json(payload)
    unique: dict[tuple[str, str], _CachedRow] = {}
    identities: dict[str, tuple[tuple[str, str], str]] = {}
    for row in (*frozen.partitions.selection.rows, *frozen.partitions.heldout.rows):
        key = " ".join(row.context.casefold().split()), " ".join(row.question.casefold().split())
        identity = key, row.answer
        if row.example_id in identities and identities[row.example_id] != identity:
            raise ValueError("A cached example_id cannot identify different inputs or gold labels")
        identities[row.example_id] = identity
        if key in unique:
            if unique[key].answer != row.answer:
                raise ValueError("Duplicate cached inputs cannot have conflicting gold labels")
            continue
        unique[key] = row
    return tuple(sorted(unique.values(), key=lambda row: row.example_id)), hashlib.sha256(payload).hexdigest()


def cached_pool_loader(data_file: Path) -> DataLoader:
    """Prepare a lazy native data-loader callable without opening the file.

    On its first call, read ``partitions.selection.rows`` and
    ``partitions.heldout.rows`` once. Their deduplicated union is the eligible
    pool; the calibration partition is excluded. Each actual seed reshuffles
    rows within the four labels, takes equally sized selection/heldout shares,
    then shuffles each output. Original stable IDs/source metadata stay intact.
    Fresh examples keep all gold/identity fields outside context/question inputs.

    Args:
        data_file: Explicit local cached JSON snapshot, not a download source.

    Returns:
        A callable accepting keyword selection_size, test_size and seed. Sizes
        must be positive multiples of four; seed must be an unsigned32-bit int.
        It returns selection examples, heldout examples and safe file lineage.
    """
    pool: tuple[_CachedRow, ...] | None = None
    file_sha256 = ""

    def load(*, selection_size: int, test_size: int, seed: int):
        nonlocal pool, file_sha256
        if any(type(size) is not int or size <= 0 or size % len(LABELS) for size in (selection_size, test_size)):
            raise ValueError("Cached pool partition sizes must be positive multiples of four")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Cached pool seed must be an unsigned32-bit integer")
        if pool is None:
            pool, file_sha256 = _read_pool(data_file)
        rng = random.Random(seed)
        selection_rows, heldout_rows = [], []
        selection_count, heldout_count = selection_size // len(LABELS), test_size // len(LABELS)
        for label in LABELS:
            candidates = [row for row in pool if row.answer == label]
            if len(candidates) < selection_count + heldout_count:
                raise ValueError(f"Not enough distinct cached {label} rows for balanced selection/heldout partitions")
            rng.shuffle(candidates)
            selection_rows.extend(candidates[:selection_count])
            heldout_rows.extend(candidates[selection_count : selection_count + heldout_count])
        rng.shuffle(selection_rows)
        rng.shuffle(heldout_rows)
        provenance: dict[str, JSONValue] = {
            "source": "cached_pool",
            "seed": seed,
            "file_sha256": file_sha256,
            "eligible_rows": len(pool),
            "calibration_rows_used": 0,
            "selection_ids": [row.example_id for row in selection_rows],
            "heldout_ids": [row.example_id for row in heldout_rows],
        }
        return [row.example() for row in selection_rows], [row.example() for row in heldout_rows], provenance

    return load
