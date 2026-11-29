"""Generic shared loader contracts do not require any installed recipe."""

import hashlib
import json
import sys

import pytest

from dspy_structure_cookbook import data


@pytest.fixture
def fake_loader(monkeypatch):
    calls = []
    monkeypatch.setattr(data, "_load_dataset", lambda *args, **kwargs: calls.append((args, kwargs)))
    return {}, calls


@pytest.fixture
def dataset():
    return data.DatasetSpec(
        "synthetic", "offline/synthetic", "a" * 40, None, "train", "test", "test-only", lambda *args: None
    )


@pytest.mark.parametrize(
    "options",
    [
        {"selection_size": 0},
        {"selection_size": -1},
        {"selection_size": True},
        {"test_size": 1.0},
        {"test_size": 0},
        {"seed": True},
        {"seed": "7"},
    ],
)
def test_invalid_sampling_options_fail_before_loading(options, fake_loader, dataset):
    _, calls = fake_loader
    with pytest.raises(ValueError):
        data.load_splits(dataset, **options)
    assert calls == []


def test_unknown_tasks_fail_before_data_loading_and_metric_construction(fake_loader):
    _, calls = fake_loader
    with pytest.raises(ValueError, match="Unknown cookbook task"):
        data.load_splits("unknown")
    with pytest.raises(ValueError, match="Unknown cookbook task"):
        data.metric_for("unknown")
    assert calls == []


def test_missing_optional_datasets_dependency_gives_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="uv sync --extra cookbook"):
        data._load_dataset("unused")


def test_shared_data_module_has_no_task_catalog_or_recipe_specific_gold_parsers():
    assert "TASKS" not in vars(data)
    assert "_numeric_answer" not in vars(data)
    assert "_normalize_squad" not in vars(data)
    assert "_example" not in vars(data)


@pytest.mark.parametrize("same_split", [False, True])
def test_explicit_synthetic_contract_loads_pinned_rows_and_reproducible_disjoint_partitions(monkeypatch, same_split):
    calls = []

    def convert(split, index, row):
        return data.make_example("synthetic", split, index, **row)

    contract = data.DatasetSpec(
        "synthetic",
        "offline/rows",
        "b" * 40,
        "fixture",
        "train",
        "train" if same_split else "test",
        "test-only",
        convert,
    )

    def load(repository, **kwargs):
        calls.append((repository, kwargs))
        return [
            {"context": f"{kwargs['split']} passage {index}", "question": "Question?", "answer": str(index)}
            for index in range(20)
        ]

    monkeypatch.setattr(data, "_load_dataset", load)
    selection, heldout, provenance = data.load_splits(contract, selection_size=3, test_size=4, seed=17)
    again = data.load_splits(contract, selection_size=3, test_size=4, seed=17)
    assert [row.toDict() for row in selection + heldout] == [row.toDict() for row in again[0] + again[1]]
    assert provenance == again[2]
    assert len(calls) == 2 * (1 if same_split else 2)
    assert all(repository == contract.repository for repository, _ in calls)
    assert all(kwargs["revision"] == contract.revision and kwargs["name"] == "fixture" for _, kwargs in calls)
    assert all("cache_dir" not in kwargs for _, kwargs in calls)
    assert {row.context for row in selection}.isdisjoint(row.context for row in heldout)
    assert {row.example_id for row in selection}.isdisjoint(row.example_id for row in heldout)
    for partition, rows in (("selection", selection), ("test", heldout)):
        record = provenance[partition]
        assert record["example_ids"] == [row.example_id for row in rows]
        encoded = json.dumps(record["rows"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        assert record["sha256"] == hashlib.sha256(encoded).hexdigest()
    assert all(set(row.inputs()) == {"context", "question"} for row in selection + heldout)
