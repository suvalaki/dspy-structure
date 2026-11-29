"""Recipe-owned gsm8k schemas, metrics and reproducible partitions; all rows are synthetic."""

import hashlib
import importlib
import json

import dspy
import pytest

from dspy_structure_cookbook import data
from dspy_structure_cookbook_gsm8k.data import DATASET

TASKS = {"gsm8k": DATASET}


@pytest.fixture
def name():
    return "gsm8k"


def load(name, **kwargs):
    return data.load_splits(TASKS[name], **kwargs)


def fixture_rows(name, split, size=60):
    return [
        {"question": f"Math {split} {index}?", "answer": f"Reasoning not used as input. #### {index * 300:,}"}
        for index in range(size)
    ]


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
        ("gsm8k", {"question": "question", "answer": "42"}),
        ("gsm8k", {"question": "question", "answer": "Reasoning #### NaN"}),
        ("gsm8k", {"question": "question", "answer": "Reasoning #### not a number"}),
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


@pytest.mark.parametrize(
    ("name", "gold", "predicted", "expected"),
    [
        ("gsm8k", "1250", "#### 1,250.000", 1.0),
        ("gsm8k", "0.5", ".50", 1.0),
        ("gsm8k", "1000", "1e3", 1.0),
        ("gsm8k", "0", "-0.00", 1.0),
        ("gsm8k", "-2.5", "-2.500", 1.0),
        ("gsm8k", "1250", "1,25,0", 0.0),
        ("gsm8k", "1250", "1251", 0.0),
        ("gsm8k", "1250", "The answer is 1250", 0.0),
        ("gsm8k", "1250", "NaN", 0.0),
        ("gsm8k", "1250", "Infinity", 0.0),
        ("gsm8k", "1250", "__import__('os').system('not executed')", 0.0),
    ],
)
def test_label_and_numeric_metrics_are_normalized_deterministic_and_bounded(name, gold, predicted, expected):
    example = dspy.Example(answer=gold, gold_answers=[gold])
    prediction = dspy.Prediction(answer=predicted)
    metric = data.metric_for(name)
    assert metric(example, prediction) == metric(example, prediction, trace=[]) == expected
    assert isinstance(metric(example, prediction), float)
    assert 0 <= metric(example, prediction) <= 1


def test_gsm8k_gold_decimal_is_normalized_without_solution_leakage(fake_loader):
    datasets, _ = fake_loader
    task = TASKS["gsm8k"]
    datasets[task.repository, "train"] = [{"question": "How much?", "answer": "Private solution #### -1,250.5000"}]
    selection, _, _ = load("gsm8k", selection_size=1, test_size=1)
    assert selection[0].answer == "-1250.5"
    assert selection[0].inputs().toDict() == {"context": "", "question": "How much?"}


def test_gsm8k_oversized_decimal_exponent_is_rejected_as_a_number():
    from dspy_structure_cookbook_gsm8k.data import numeric_answer

    assert numeric_answer("1e99999999999999999999") is None
