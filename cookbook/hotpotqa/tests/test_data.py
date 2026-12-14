"""Offline dataset and official-metric contracts for the HotpotQA cookbook."""

import copy
import json
from pathlib import Path

import dspy
import pytest
from pydantic import ValidationError

from dspy_structure_cookbook_hotpotqa.data import Row, load_data, metric, normalize, scores


def row(index=0, kind="bridge"):
    return {
        "_id": f"question-{index:03}",
        "question": f"Where did person {index} grow up?",
        "answer": "New York City",
        "context": [["Biography", [f"Person {index} grew up in New York City."]], ["City", ["It is in the USA."]]],
        "supporting_facts": [["Biography", 0], ["City", 0]],
        "type": kind,
        "level": "hard",
    }


def write_rows(tmp_path: Path, rows=None):
    path = tmp_path / "hotpot.json"
    if rows is None:
        rows = [row(index, "bridge" if index < 12 else "comparison") for index in range(20)]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_seeded_split_has_exact_proportions_disjointness_and_no_gold_inputs(tmp_path):
    result = load_data(write_rows(tmp_path), selection_size=5, test_size=5, seed=31)
    assert len(result.selection) == len(result.heldout) == 5
    assert sum(example.question_type == "bridge" for example in result.selection) == 3
    assert sum(example.question_type == "bridge" for example in result.heldout) == 3
    assert set(result.identity.selection_ids).isdisjoint(result.identity.heldout_ids)
    assert result.identity.eligible_rows == 20
    assert result.identity.data_seed == 31
    for digest in (
        result.identity.dataset_sha256,
        result.identity.selection_sha256,
        result.identity.heldout_sha256,
    ):
        assert len(digest) == 64
        int(digest, 16)
    for example in (*result.selection, *result.heldout):
        assert set(example.inputs().keys()) == {"question", "context"}
        assert example.answer == "New York City"
        assert example.supporting_facts == [("Biography", 0), ("City", 0)]


def test_same_seed_reproduces_and_different_seed_changes_data(tmp_path):
    path = write_rows(tmp_path)
    first = load_data(path, selection_size=5, test_size=5, seed=5)
    repeat = load_data(path, selection_size=5, test_size=5, seed=5)
    changed = load_data(path, selection_size=5, test_size=5, seed=6)
    assert first.identity == repeat.identity
    assert [example.toDict() for example in first.selection] == [example.toDict() for example in repeat.selection]
    assert set(first.identity.selection_ids) != set(changed.identity.selection_ids)
    assert first.identity.selection_sha256 != changed.identity.selection_sha256
    # An application mutating its own example does not poison a subsequent load.
    first.selection[0].context[0][1][0] = "Changed after selection"
    assert load_data(path, selection_size=5, test_size=5, seed=5).identity == repeat.identity


def test_input_order_does_not_change_seeded_membership(tmp_path):
    rows = [row(index, "comparison" if index % 2 else "bridge") for index in range(20)]
    path = write_rows(tmp_path, rows)
    first = load_data(path, selection_size=7, test_size=3, seed=0)
    path.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
    reordered = load_data(path, selection_size=7, test_size=3, seed=0)
    assert reordered.identity.selection_ids == first.identity.selection_ids
    assert reordered.identity.heldout_sha256 == first.identity.heldout_sha256
    assert reordered.identity.dataset_sha256 != first.identity.dataset_sha256


def test_single_stratum_and_small_uneven_sizes_are_valid(tmp_path):
    result = load_data(
        write_rows(tmp_path, [row(index) for index in range(5)]), selection_size=1, test_size=4, seed=2**32 - 1
    )
    assert len(result.selection) == 1
    assert len(result.heldout) == 4
    assert all(example.question_type == "bridge" for example in (*result.selection, *result.heldout))


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_sizes_fail_before_file_reads(tmp_path, size):
    with pytest.raises(ValueError, match="positive integers"):
        load_data(tmp_path / "missing.json", selection_size=size, test_size=1, seed=0)
    with pytest.raises(ValueError, match="positive integers"):
        load_data(tmp_path / "missing.json", selection_size=1, test_size=size, seed=0)


@pytest.mark.parametrize("seed", [-1, 2**32, False, 1.5])
def test_invalid_seeds_fail_before_file_reads(tmp_path, seed):
    with pytest.raises(ValueError, match="unsigned32"):
        load_data(tmp_path / "missing.json", selection_size=1, test_size=1, seed=seed)


def test_insufficient_rows_and_duplicate_ids_are_rejected(tmp_path):
    path = write_rows(tmp_path, [row(0)])
    with pytest.raises(ValueError, match="Not enough"):
        load_data(path, selection_size=1, test_size=1, seed=0)
    path = write_rows(tmp_path, [row(0), row(0)])
    with pytest.raises(ValueError, match="IDs must be unique"):
        load_data(path, selection_size=1, test_size=1, seed=0)


def test_duplicate_inputs_cannot_cross_partitions_under_different_ids(tmp_path):
    duplicate = copy.deepcopy(row(0))
    duplicate["_id"] = "other-id"
    duplicate["question"] = "  WHERE did person 0 grow up?  "
    path = write_rows(tmp_path, [row(0), duplicate])
    with pytest.raises(ValueError, match="duplicate model inputs"):
        load_data(path, selection_size=1, test_size=1, seed=0)


@pytest.mark.parametrize(
    "update",
    [
        {"question": " "},
        {"answer": 5},
        {"type": "unknown"},
        {"context": []},
        {"context": [["Biography", []]]},
        {"context": [["Biography", ["One"]], ["Biography", ["Two"]]]},
        {"supporting_facts": []},
        {"supporting_facts": [["Missing title", 0]]},
        {"supporting_facts": [["Biography", 1]]},
        {"supporting_facts": [["Biography", -1]]},
        {"supporting_facts": [["Biography", True]]},
        {"supporting_facts": [["Biography", "0"]]},
    ],
)
def test_malformed_rows_fail_validation(update):
    with pytest.raises(ValidationError):
        Row.model_validate({**row(), **update})


def test_invalid_json_and_missing_file_propagate(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing.json", selection_size=1, test_size=1, seed=0)
    path = tmp_path / "invalid.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_data(path, selection_size=1, test_size=1, seed=0)


def test_fresh_examples_do_not_share_mutable_gold_or_context():
    source = Row.model_validate(row())
    one, two = source.example(), source.example()
    one.context[0][1].append("Changed")
    one.supporting_facts.clear()
    assert two.context[0][1] == ["Person 0 grew up in New York City."]
    assert two.supporting_facts == [("Biography", 0), ("City", 0)]


def test_official_partial_answer_supporting_and_joint_metrics():
    example = Row.model_validate(row()).example()
    prediction = dspy.Prediction(
        answer="New York", supporting_facts=[("Biography", 0), ("City", 0), ("Wrong", 3), ("City", 0)]
    )
    result = scores(example, prediction)
    assert result.answer_em == result.supporting_em == result.joint_em == 0
    assert result.answer_precision == result.supporting_recall == 1
    assert result.answer_recall == result.supporting_precision == pytest.approx(2 / 3)
    assert result.answer_f1 == result.supporting_f1 == pytest.approx(0.8)
    assert result.joint_precision == result.joint_recall == result.joint_f1 == pytest.approx(2 / 3)
    assert metric(example, prediction) == pytest.approx(0.8)


def test_perfect_normalized_answer_and_supporting_predictions():
    example = Row.model_validate(row()).example()
    prediction = dspy.Prediction(answer="The New York City!", supporting_facts=example.supporting_facts)
    assert set(scores(example, prediction).model_dump().values()) == {1.0}
    assert normalize(" The,  Blue-Bird! ") == "bluebird"


@pytest.mark.parametrize(
    "gold,prediction", [("yes", "yes no"), ("no", "no kidding"), ("new york", "noanswer"), ("yes", "no")]
)
def test_official_boolean_and_noanswer_rules_do_not_award_token_overlap(gold, prediction):
    example = dspy.Example(answer=gold, supporting_facts=[])
    result = scores(example, dspy.Prediction(answer=prediction, supporting_facts=[]))
    assert result.answer_em == result.answer_f1 == result.answer_precision == result.answer_recall == 0


def test_empty_normalized_answers_follow_official_zero_f1_rule():
    example = dspy.Example(answer="the", supporting_facts=[])
    result = scores(example, dspy.Prediction(answer="a", supporting_facts=[]))
    assert result.answer_em == result.supporting_em == result.joint_em == 1
    assert result.answer_f1 == result.supporting_f1 == result.joint_f1 == 0


def test_missing_predictions_score_zero_and_invalid_types_fail_explicitly():
    example = Row.model_validate(row()).example()
    assert metric(example, dspy.Prediction()) == 0
    result = scores(example, dspy.Prediction())
    assert set(result.model_dump().values()) == {0.0}
    with pytest.raises(ValueError, match="must be a string"):
        metric(example, dspy.Prediction(answer=123))
    with pytest.raises(ValueError, match="must be a string"):
        scores(example, dspy.Prediction(answer=[]))
    with pytest.raises(ValidationError):
        scores(example, dspy.Prediction(answer="New York City", supporting_facts=[("Biography", -1)]))


@pytest.mark.parametrize("title", ["", "   ", " Biography "])
def test_well_shaped_wrong_titles_are_false_positives_without_repair(title):
    example = Row.model_validate(row()).example()
    prediction = dspy.Prediction(answer="New York City", supporting_facts=[("Biography", 0), (title, 0)])
    result = scores(example, prediction)
    assert result.answer_f1 == 1
    assert result.supporting_precision == result.supporting_recall == result.supporting_f1 == 0.5
    assert result.supporting_em == result.joint_em == 0
    assert result.joint_f1 == 0.5
    assert prediction.supporting_facts == [("Biography", 0), (title, 0)]


@pytest.mark.parametrize("facts", [[["Biography"]], [["Biography", -1]], [["Biography", True]], [["Biography", "0"]]])
def test_prediction_shape_and_sentence_index_errors_remain_explicit(facts):
    example = Row.model_validate(row()).example()
    with pytest.raises(ValidationError):
        scores(example, dspy.Prediction(answer="New York City", supporting_facts=facts))


@pytest.mark.parametrize("title", ["", "   "])
def test_gold_titles_still_require_nonempty_text(title):
    value = row()
    value["context"][0][0] = title
    value["supporting_facts"][0][0] = title
    with pytest.raises(ValidationError):
        Row.model_validate(value)
