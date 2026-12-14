"""Cached eligible rows are repartitioned lazily, fairly and reproducibly."""

import json
from collections import Counter
from pathlib import Path

import pytest

from dspy_structure_cookbook_ag_news.data import LABELS
from dspy_structure_cookbook_sampler_comparison.seeded_data import cached_pool_loader


def frozen_pool(path, *, per_label=6):
    eligible = [
        {
            "context": f"Eligible article {label} {index}",
            "question": "Which news category fits this article?",
            "answer": label,
            "gold_answers": [label] if index % 2 else None,
            "example_id": f"eligible-{label}-{index}",
            "source_split": "train" if index % 2 else "test",
        }
        for label in LABELS
        for index in range(per_label)
    ]
    calibration = [
        {
            "context": f"Reserved calibration article {index}",
            "question": "Which category?",
            "answer": LABELS[index % len(LABELS)],
            "example_id": f"calibration-reserved-{index}",
        }
        for index in range(100)
    ]
    value = {
        "partitions": {
            "selection": {"rows": eligible[::2]},
            "heldout": {"rows": eligible[1::2]},
            "calibration": {"rows": calibration},
        }
    }
    path.write_text(json.dumps(value), encoding="utf-8")
    return value


def identities(rows):
    return tuple(row.example_id for row in rows)


def test_loader_is_lazy_and_reads_eligible_file_only_once(monkeypatch, tmp_path):
    path = tmp_path / "frozen.json"
    loader = cached_pool_loader(path)
    assert not path.exists()
    frozen_pool(path)
    native_open = Path.open
    reads = []

    def opening(self, *args, **kwargs):
        if self == path:
            reads.append(self)
        return native_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    first = loader(selection_size=8, test_size=16, seed=14)
    second = loader(selection_size=8, test_size=16, seed=14)
    assert reads == [path]
    assert identities(first[0]) == identities(second[0])
    assert first[0] is not second[0] and first[0][0] is not second[0][0]
    first[0][0].context = "local mutation"
    assert second[0][0].context != "local mutation"


def test_split_is_balanced_disjoint_and_excludes_all_reserved_calibration_rows(tmp_path):
    path = tmp_path / "frozen.json"
    frozen_pool(path, per_label=150)
    selection, heldout, metadata = cached_pool_loader(path)(selection_size=200, test_size=400, seed=20261230)
    assert Counter(row.answer for row in selection) == dict.fromkeys(LABELS, 50)
    assert Counter(row.answer for row in heldout) == dict.fromkeys(LABELS, 100)
    assert set(identities(selection)).isdisjoint(identities(heldout))
    assert all(row.example_id.startswith("eligible-") for row in selection + heldout)
    assert all(set(row.inputs()) == {"context", "question"} for row in selection + heldout)
    assert not any("calibration" in row.context for row in selection + heldout)
    assert metadata["source"] == "cached_pool" and metadata["seed"] == 20261230
    assert metadata["eligible_rows"] == 600 and len(metadata["file_sha256"]) == 64


def test_split_membership_changes_with_seed_and_is_independent_of_prior_call_order(tmp_path):
    path = tmp_path / "frozen.json"
    frozen_pool(path)
    loader = cached_pool_loader(path)
    first = loader(selection_size=8, test_size=16, seed=101)
    second = loader(selection_size=8, test_size=16, seed=102)
    repeated = loader(selection_size=8, test_size=16, seed=101)
    reset = cached_pool_loader(path)(selection_size=8, test_size=16, seed=101)
    assert set(identities(first[0])) != set(identities(second[0]))
    assert (identities(first[0]), identities(first[1])) == (identities(repeated[0]), identities(repeated[1]))
    assert (identities(first[0]), identities(first[1])) == (identities(reset[0]), identities(reset[1]))


@pytest.mark.parametrize("selection_size,test_size", [(0, 4), (4, 0), (3, 4), (4, 6), (8, 20)])
def test_cached_pool_rejects_unbalanced_or_unavailable_requests(tmp_path, selection_size, test_size):
    path = tmp_path / "frozen.json"
    frozen_pool(path)
    with pytest.raises(ValueError):
        cached_pool_loader(path)(selection_size=selection_size, test_size=test_size, seed=7)


@pytest.mark.parametrize("seed", [-1, 2**32, True, "7"])
def test_cached_pool_requires_an_unsigned_integer_seed_without_opening_invalid_requests(tmp_path, seed):
    with pytest.raises(ValueError, match="unsigned32"):
        cached_pool_loader(tmp_path / "missing.json")(selection_size=4, test_size=4, seed=seed)


def test_duplicate_eligible_rows_are_not_multiple_sampling_units(tmp_path):
    path = tmp_path / "frozen.json"
    value = frozen_pool(path)
    value["partitions"]["heldout"]["rows"].append(dict(value["partitions"]["selection"]["rows"][0]))
    # Calibration is not an eligible data source or a schema-validation target.
    value["partitions"]["calibration"]["rows"] = [{"not": "an eligible example"}]
    path.write_text(json.dumps(value))
    selection, heldout, metadata = cached_pool_loader(path)(selection_size=8, test_size=16, seed=7)
    assert len(set(identities(selection + heldout))) == metadata["eligible_rows"] == 24


@pytest.mark.parametrize(
    "defect", ["conflicting_gold", "reused_id", "missing_id", "invalid_label", "blank", "missing_pool", "gold_answers"]
)
def test_invalid_eligible_rows_fail_before_a_split_is_exposed(tmp_path, defect):
    path = tmp_path / "frozen.json"
    value = frozen_pool(path)
    first = value["partitions"]["selection"]["rows"][0]
    if defect == "conflicting_gold":
        duplicate = {
            **first,
            "answer": next(label for label in LABELS if label != first["answer"]),
            "example_id": "a-distinct-id-with-conflicting-gold",
        }
        value["partitions"]["heldout"]["rows"].append(duplicate)
    elif defect == "reused_id":
        value["partitions"]["heldout"]["rows"][0]["example_id"] = first["example_id"]
    elif defect == "missing_id":
        del first["example_id"]
    elif defect == "invalid_label":
        first["answer"] = "unknown-label"
    elif defect == "blank":
        first["context"] = " "
    elif defect == "gold_answers":
        first["gold_answers"] = [next(label for label in LABELS if label != first["answer"])]
    else:
        del value["partitions"]["heldout"]
    path.write_text(json.dumps(value))
    with pytest.raises((KeyError, TypeError, ValueError)):
        cached_pool_loader(path)(selection_size=8, test_size=16, seed=7)
