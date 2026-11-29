"""Offline fixture data validates real-loader boundaries, partitioning and metrics."""

import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import dspy
import pytest

from dspy_structure_cookbook import data
from dspy_structure_cookbook.catalog import TASK_NAMES, dataset_for

TASKS = {name: dataset_for(name) for name in TASK_NAMES}


def load(name, **kwargs):
    return data.load_splits(TASKS[name], **kwargs)


def fixture_rows(name, split, size=60):
    rows = []
    for index in range(size):
        if name == "sst2":
            row = {"sentence": f"Movie review {index}", "label": index % 2, "idx": index}
        elif name == "ag_news":
            row = {"text": f"News {split} {index}", "label": index % 4}
        elif name == "boolq":
            row = {"passage": f"Passage {index}", "question": f"Question {index}?", "answer": bool(index % 2)}
        elif name == "gsm8k":
            row = {"question": f"Math {split} {index}?", "answer": f"Reasoning not used as input. #### {index * 300:,}"}
        else:
            row = {
                "id": f"qa-{index}",
                "context": f"Shared passage {index // 3}",
                "question": f"Question {index}?",
                "answers": {"text": [f"Answer {index}", f"Alternative {index}"], "answer_start": [0, 1]},
            }
        rows.append(row)
    return rows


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


@pytest.mark.parametrize("name", TASKS)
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


@pytest.mark.parametrize("name", TASKS)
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


@pytest.mark.parametrize("name", TASKS)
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


def test_content_changes_keep_row_identity_but_change_content_provenance(fake_loader):
    datasets, _ = fake_loader
    _, _, before = load("sst2", selection_size=2, test_size=2)
    index = before["selection"]["row_indices"][0]
    datasets[TASKS["sst2"].repository, "validation"][index]["sentence"] += " Changed content."
    _, _, after = load("sst2", selection_size=2, test_size=2)
    assert before["selection"]["example_ids"] == after["selection"]["example_ids"]
    assert before["selection"]["sha256"] != after["selection"]["sha256"]


@pytest.mark.parametrize("name", TASKS)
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


def test_duplicate_inputs_are_excluded_across_official_train_and_test_even_when_labels_differ(fake_loader):
    datasets, _ = fake_loader
    repository = TASKS["ag_news"].repository
    datasets[repository, "train"] = [{"text": " SAME    content ", "label": 0}]
    datasets[repository, "test"] = [{"text": "same content", "label": 3}, {"text": "Distinct news", "label": 1}]
    selection, heldout, _ = load("ag_news", selection_size=1, test_size=1)
    assert selection[0].answer == "world"
    assert heldout[0].context == "Distinct news"
    assert heldout[0].answer == "sports"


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


@pytest.mark.parametrize("name", ["sst2", "squad"])
def test_insufficient_disjoint_rows_or_context_groups_fail_explicitly(name, fake_loader):
    datasets, _ = fake_loader
    task = TASKS[name]
    rows = fixture_rows(name, task.selection_split, size=2)
    datasets[task.repository, task.selection_split] = rows
    with pytest.raises(ValueError, match="Not enough distinct eligible"):
        load(name, selection_size=1, test_size=2)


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
def test_invalid_sampling_options_fail_before_loading(options, fake_loader):
    _, calls = fake_loader
    with pytest.raises(ValueError):
        load("sst2", **options)
    assert calls == []


def test_unknown_tasks_fail_before_data_loading_and_metric_construction(fake_loader):
    _, calls = fake_loader
    with pytest.raises(ValueError, match="Unknown cookbook task"):
        data.load_splits("unknown")
    with pytest.raises(ValueError, match="Unknown cookbook task"):
        data.metric_for("unknown")
    assert calls == []


@pytest.mark.parametrize(
    ("name", "row"),
    [
        ("sst2", {"sentence": "review", "label": -1}),
        ("sst2", {"sentence": "review", "label": True}),
        ("sst2", {"sentence": "review", "label": "1"}),
        ("sst2", {"sentence": "", "label": 1}),
        ("ag_news", {"text": "news", "label": 4}),
        ("ag_news", {"label": 1}),
        ("boolq", {"passage": "passage", "question": "question", "answer": 1}),
        ("boolq", {"passage": None, "question": "question", "answer": True}),
        ("gsm8k", {"question": "question", "answer": "42"}),
        ("gsm8k", {"question": "question", "answer": "Reasoning #### NaN"}),
        ("gsm8k", {"question": "question", "answer": "Reasoning #### not a number"}),
        ("squad", {"context": "passage", "question": "question", "answers": {"text": []}}),
        ("squad", {"context": "passage", "question": "question", "answers": {"text": [""]}}),
        ("squad", {"context": "passage", "question": "question", "answers": {"text": "answer"}}),
        ("squad", {"context": "passage", "question": "question", "answers": None}),
        ("squad", "not a dataset row"),
    ],
)
def test_bad_source_schemas_and_labels_fail_without_silent_coercion(name, row, fake_loader):
    datasets, _ = fake_loader
    task = TASKS[name]
    datasets[task.repository, task.selection_split] = [row]
    with pytest.raises(ValueError):
        load(name, selection_size=1, test_size=1)


@pytest.mark.parametrize(
    ("name", "gold", "predicted", "expected"),
    [
        ("sst2", "positive", " POSITIVE. ", 1.0),
        ("sst2", "negative", '"negative"', 1.0),
        ("sst2", "positive", "This review is positive", 0.0),
        ("sst2", "positive", "negative", 0.0),
        ("ag_news", "science_technology", "SCIENCE_TECHNOLOGY", 1.0),
        ("ag_news", "world", "business", 0.0),
        ("boolq", "yes", "Yes!", 1.0),
        ("boolq", "no", "true", 0.0),
        ("boolq", "no", None, 0.0),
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


@pytest.mark.parametrize(
    ("prediction", "golds", "f1", "exact"),
    [
        ("The NEW York City!", ["different", "New York City"], 1.0, 1.0),
        ("red blue blue", ["red blue"], 0.8, 0.0),
        ("red", ["red blue"], 2 / 3, 0.0),
        ("different", ["red blue"], 0.0, 0.0),
        ("", ["red blue"], 0.0, 0.0),
        ("the", ["a"], 1.0, 1.0),
    ],
)
def test_squad_uses_maximum_official_style_token_f1_and_secondary_exact_match(prediction, golds, f1, exact):
    example = dspy.Example(answer=golds[0], gold_answers=golds)
    prediction = dspy.Prediction(answer=prediction)
    assert data.metric_for("squad")(example, prediction) == pytest.approx(f1)
    assert data.squad_exact_match(example, prediction) == exact


def test_missing_prediction_answers_score_zero():
    example = dspy.Example(answer="yes", gold_answers=["yes"])
    assert data.metric_for("boolq")(example, dspy.Prediction()) == 0.0
    assert data.metric_for("squad")(example, dspy.Prediction()) == 0.0


def test_missing_optional_datasets_dependency_gives_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="uv sync --extra cookbook"):
        data._load_dataset("unused")


def test_import_and_metrics_do_not_import_optional_datasets_dependency():
    script = """
import sys
from dspy_structure_cookbook.data import metric_for
assert callable(metric_for("sst2"))
assert "datasets" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("name", TASK_NAMES)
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


@pytest.mark.parametrize("name", TASK_NAMES)
def test_refactor_preserves_exact_historical_row_partition_and_provenance(name, fake_loader, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "evidence/cookbook/source-snapshot/examples/cookbook/data.py"
    spec = importlib.util.spec_from_file_location("historical_cookbook_data", source)
    historical = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, historical)
    spec.loader.exec_module(historical)
    monkeypatch.setattr(historical, "_load_dataset", data._load_dataset)
    old_selection, old_test, old_provenance = historical.load_splits(name, selection_size=4, test_size=5, seed=19)
    selection, heldout, provenance = load(name, selection_size=4, test_size=5, seed=19)
    assert provenance == old_provenance
    assert [row.toDict() for row in selection + heldout] == [row.toDict() for row in old_selection + old_test]


@pytest.mark.parametrize("name", TASK_NAMES)
def test_recipe_pydantic_row_contracts_reject_whitespace_only_source_inputs(name):
    row = fixture_rows(name, "validation", 1)[0]
    key = {"sst2": "sentence", "ag_news": "text", "boolq": "passage", "gsm8k": "question", "squad": "context"}[name]
    row[key] = "   \t\n"
    with pytest.raises(ValueError, match="non-whitespace"):
        TASKS[name].convert_row("validation", 0, row)


def test_gsm8k_oversized_decimal_exponent_is_rejected_as_a_number():
    from dspy_structure_cookbook_gsm8k.data import numeric_answer

    assert numeric_answer("1e99999999999999999999") is None


def test_shared_data_module_has_no_task_catalog_or_recipe_specific_gold_parsers():
    assert "TASKS" not in vars(data)
    assert "_numeric_answer" not in vars(data)
    assert "_normalize_squad" not in vars(data)
    assert "_example" not in vars(data)
