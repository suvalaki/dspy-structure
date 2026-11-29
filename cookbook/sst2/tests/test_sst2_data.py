"""Recipe-owned sst2 schemas, metrics and reproducible partitions; all rows are synthetic."""

import hashlib
import importlib
import json
import subprocess
import sys

import dspy
import pytest

from dspy_structure_cookbook import data
from dspy_structure_cookbook_sst2.data import DATASET

TASKS = {"sst2": DATASET}


@pytest.fixture
def name():
    return "sst2"


def load(name, **kwargs):
    return data.load_splits(TASKS[name], **kwargs)


def fixture_rows(name, split, size=60):
    return [{"sentence": f"Movie review {index}", "label": index % 2, "idx": index} for index in range(size)]


@pytest.fixture
def fake_loader(monkeypatch):
    datasets = {}
    calls = []
    for name, task in TASKS.items():
        for split in (task.selection_split, task.test_split):
            datasets[task.repository, split] = fixture_rows(name, split)

    def load(repository, **kwargs):
        calls.append((repository, kwargs))
        return datasets[repository, kwargs["split"]]

    monkeypatch.setattr(data, "_load_dataset", load)
    return datasets, calls


def test_loading_uses_pinned_upstream_splits_configuration_and_native_cache_defaults(name, fake_loader):
    _, calls = fake_loader
    selection, heldout, provenance = load(name, selection_size=3, test_size=4)
    task = TASKS[name]
    assert len(selection) == 3
    assert len(heldout) == 4
    assert len(calls) == len({task.selection_split, task.test_split})
    assert {kwargs["split"] for _, kwargs in calls} == {task.selection_split, task.test_split}
    for repository, kwargs in calls:
        assert repository == task.repository
        assert kwargs["revision"] == task.revision
        assert len(kwargs["revision"]) == 40
        assert kwargs["name"] == task.configuration
        assert "cache_dir" not in kwargs
    assert provenance["dataset"] == task.repository
    assert provenance["revision"] == task.revision
    assert provenance["configuration"] == task.configuration
    assert provenance["license"] == task.license
    assert task.revision in provenance["dataset_card"]
    json.dumps(provenance, allow_nan=False)


def test_examples_expose_only_context_and_question_as_inputs_with_valid_gold_outputs(name, fake_loader):
    selection, heldout, _ = load(name, selection_size=3, test_size=4)
    for example in selection + heldout:
        assert set(example.inputs().keys()) == {"context", "question"}
        assert all(isinstance(value, str) for value in example.inputs().values())
        assert set(example.labels().keys()) == {"answer", "gold_answers", "example_id", "source_split"}
        assert isinstance(example.answer, str)
        assert example.gold_answers[0] == example.answer
        assert isinstance(example.example_id, str)
        assert example.source_split in {TASKS[name].selection_split, TASKS[name].test_split}
        assert data.metric_for(name)(example, dspy.Prediction(answer=example.answer)) == 1.0
    if name == "gsm8k":
        assert all(example.context == "" for example in selection + heldout)
        assert all("Reasoning" not in example.question for example in selection + heldout)


def test_sampling_is_deterministic_seeded_and_records_exact_indices_and_hashes(name, fake_loader):
    datasets, _ = fake_loader
    selection, heldout, provenance = load(name, selection_size=3, test_size=4, seed=17)
    again_selection, again_heldout, again_provenance = load(name, selection_size=3, test_size=4, seed=17)
    assert [example.toDict() for example in selection] == [example.toDict() for example in again_selection]
    assert [example.toDict() for example in heldout] == [example.toDict() for example in again_heldout]
    assert provenance == again_provenance
    assert provenance != load(name, selection_size=3, test_size=4, seed=18)[2]
    for partition, examples in (("selection", selection), ("test", heldout)):
        record = provenance[partition]
        assert record["row_indices"] == [row["row_index"] for row in record["rows"]]
        assert record["example_ids"] == [example.example_id for example in examples]
        for example, row in zip(examples, record["rows"], strict=True):
            raw = datasets[TASKS[name].repository, record["source_split"]][row["row_index"]]
            assert example.example_id == f"{name}:{record['source_split']}:{row['row_index']}"
            assert raw is not None
            content = {
                "context": example.context,
                "question": example.question,
                "answer": example.answer,
                "gold_answers": example.gold_answers,
            }
            encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            assert row["content_sha256"] == hashlib.sha256(encoded).hexdigest()
            assert len(row["input_sha256"]) == 64
        encoded = json.dumps(record["rows"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        assert record["sha256"] == hashlib.sha256(encoded).hexdigest()


def test_partitions_are_disjoint_in_ids_and_normalized_input_content(name, fake_loader):
    selection, heldout, _ = load(name, selection_size=10, test_size=12)

    def inputs(examples):
        return {
            (" ".join(row.context.casefold().split()), " ".join(row.question.casefold().split())) for row in examples
        }

    assert len(inputs(selection)) == len(selection)
    assert len(inputs(heldout)) == len(heldout)
    assert inputs(selection).isdisjoint(inputs(heldout))
    assert {row.example_id for row in selection}.isdisjoint(row.example_id for row in heldout)
    if name == "squad":
        assert {row.context for row in selection}.isdisjoint(row.context for row in heldout)


@pytest.mark.parametrize(
    ("name", "row"),
    [
        ("sst2", {"sentence": "review", "label": -1}),
        ("sst2", {"sentence": "review", "label": True}),
        ("sst2", {"sentence": "review", "label": "1"}),
        ("sst2", {"sentence": "", "label": 1}),
    ],
)
def test_bad_source_schemas_and_labels_fail_without_silent_coercion(name, row, fake_loader):
    datasets, _ = fake_loader
    task = TASKS[name]
    datasets[task.repository, task.selection_split] = [row]
    with pytest.raises(ValueError):
        load(name, selection_size=1, test_size=1)


def test_recipe_owned_data_and_library_loader_use_the_same_explicit_contract(name, fake_loader):
    module = importlib.import_module(f"dspy_structure_cookbook_{name}.data")
    recipe = importlib.import_module(f"dspy_structure_cookbook_{name}.recipe").build()
    assert recipe.dataset is module.DATASET
    assert recipe.dataset.convert_row.__module__ == module.__name__
    assert recipe.metric is module.metric
    expected = module.load_splits(selection_size=2, test_size=3, seed=11)
    actual = recipe.load_splits(selection_size=2, test_size=3, seed=11)
    assert actual[2] == expected[2]
    assert [row.toDict() for row in actual[0] + actual[1]] == [row.toDict() for row in expected[0] + expected[1]]


def test_recipe_pydantic_row_contracts_reject_whitespace_only_source_inputs(name):
    row = fixture_rows(name, "validation", 1)[0]
    key = {"sst2": "sentence", "ag_news": "text", "boolq": "passage", "gsm8k": "question", "squad": "context"}[name]
    row[key] = "   \t\n"
    with pytest.raises(ValueError, match="non-whitespace"):
        TASKS[name].convert_row("validation", 0, row)


def test_content_changes_keep_row_identity_but_change_content_provenance(fake_loader):
    datasets, _ = fake_loader
    _, _, before = load("sst2", selection_size=2, test_size=2)
    index = before["selection"]["row_indices"][0]
    datasets[TASKS["sst2"].repository, "validation"][index]["sentence"] += " Changed content."
    _, _, after = load("sst2", selection_size=2, test_size=2)
    assert before["selection"]["example_ids"] == after["selection"]["example_ids"]
    assert before["selection"]["sha256"] != after["selection"]["sha256"]


def test_duplicate_rows_within_a_partition_are_not_repeated(fake_loader):
    datasets, _ = fake_loader
    repository = TASKS["sst2"].repository
    datasets[repository, "validation"] = [
        {"sentence": "Review one", "label": 1},
        {"sentence": "  REVIEW  ONE ", "label": 0},
        {"sentence": "Review two", "label": 1},
        {"sentence": "Review three", "label": 0},
    ]
    selection, heldout, _ = load("sst2", selection_size=2, test_size=1)
    content = {" ".join(row.context.casefold().split()) for row in selection + heldout}
    assert len(content) == 3


def test_insufficient_disjoint_rows_or_context_groups_fail_explicitly(name, fake_loader):
    datasets, _ = fake_loader
    task = TASKS[name]
    rows = fixture_rows(name, task.selection_split, size=2)
    datasets[task.repository, task.selection_split] = rows
    with pytest.raises(ValueError, match="Not enough distinct eligible"):
        load(name, selection_size=1, test_size=2)


@pytest.mark.parametrize(
    ("name", "gold", "predicted", "expected"),
    [
        ("sst2", "positive", " POSITIVE. ", 1.0),
        ("sst2", "negative", '"negative"', 1.0),
        ("sst2", "positive", "This review is positive", 0.0),
        ("sst2", "positive", "negative", 0.0),
    ],
)
def test_label_and_numeric_metrics_are_normalized_deterministic_and_bounded(name, gold, predicted, expected):
    example = dspy.Example(answer=gold, gold_answers=[gold])
    prediction = dspy.Prediction(answer=predicted)
    metric = data.metric_for(name)
    assert metric(example, prediction) == metric(example, prediction, trace=[]) == expected
    assert isinstance(metric(example, prediction), float)
    assert 0 <= metric(example, prediction) <= 1


def test_import_and_metrics_do_not_import_optional_datasets_dependency():
    script = """
import sys
from dspy_structure_cookbook.data import metric_for
assert callable(metric_for("sst2"))
assert "datasets" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=30)
