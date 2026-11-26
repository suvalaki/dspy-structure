"""Executable evidence for the complete decorator-driven document review tree."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import dspy
import pytest
from dspy._vendor.lm15.transports import StdlibTransport

import dspy_structure.registry as registry_module
from dspy_structure import ComponentRegistry, StructuralOptimizer, TypedModule, get_default_registry


@pytest.fixture
def review_example(monkeypatch):
    """Import decorators under a fresh registry without collection-time effects."""
    monkeypatch.setattr(registry_module, "_default_registry", ComponentRegistry())
    name = "examples.document_review"
    package = importlib.import_module("examples")
    previous_module = sys.modules.pop(name, None)
    missing = object()
    previous_attribute = vars(package).pop("document_review", missing)
    try:
        yield importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
        vars(package).pop("document_review", None)
        if previous_module is not None:
            sys.modules[name] = previous_module
        if previous_attribute is not missing:
            vars(package)["document_review"] = previous_attribute


def signature_names(tree):
    return {item["signature"].rsplit(".", 1)[-1] for item in tree}


def replay(example, *, flat=False, params=None):
    optimizer = StructuralOptimizer(metric=example.metric, max_full_evals=1)
    selected = example.reference_parameters(flat=flat) if params is None else params
    return optimizer.reconstruct(example.ReviewDocument(), params=selected)


def test_two_explicit_decorated_implementations_exist_for_every_signature(review_example):
    expected = {
        "ReviewSignature": {"review-pipeline", "review-unique"},
        "ExtractionSignature": {"extract-hierarchical", "extract-flat"},
        "ParsingSignature": {"parse-sentences", "parse-lines"},
        "SummarySignature": {"summary-all", "summary-first"},
        "AssessmentSignature": {"assess-individual", "assess-batch"},
        "RuleSignature": {"rule-words", "rule-substring"},
        "CombinationSignature": {"combine-all", "combine-first"},
    }
    registry = get_default_registry()
    assert len(registry.components) == 14
    for name, ids in expected.items():
        entries = registry.find(getattr(review_example, name))
        assert {entry.id for entry in entries} == ids
        assert all(issubclass(entry.factory, TypedModule) for entry in entries)


def test_hierarchical_reference_resolves_the_complete_review_tree(review_example):
    params = review_example.reference_parameters()
    assert len(params) == 7
    assert params["root"] == "review-pipeline"
    assert set(params.values()) == {
        "review-pipeline",
        "extract-hierarchical",
        "parse-sentences",
        "summary-all",
        "assess-individual",
        "rule-words",
        "combine-all",
    }
    program = replay(review_example)
    tree = review_example.describe_program(program)
    assert len(tree) == 7
    assert signature_names(tree) == {
        "ReviewSignature",
        "ExtractionSignature",
        "ParsingSignature",
        "SummarySignature",
        "AssessmentSignature",
        "RuleSignature",
        "CombinationSignature",
    }
    nodes = {node["signature"].rsplit(".", 1)[-1]: node for node in tree}
    extraction = nodes["ExtractionSignature"]["path"]
    assessment = nodes["AssessmentSignature"]["path"]
    assert nodes["ParsingSignature"]["path"].startswith(extraction)
    assert "parse_document" in nodes["ParsingSignature"]["path"]
    assert nodes["SummarySignature"]["path"].startswith(extraction)
    assert "summarize" in nodes["SummarySignature"]["path"]
    assert nodes["RuleSignature"]["path"].startswith(assessment)
    assert "check_individual_rule" in nodes["RuleSignature"]["path"]
    assert nodes["CombinationSignature"]["path"].startswith(assessment)
    assert "combine_results" in nodes["CombinationSignature"]["path"]
    assert all(node["implementation"] for node in tree)


def test_flat_extraction_has_same_contract_and_no_parser_or_summary_branch(review_example):
    params = review_example.reference_parameters(flat=True)
    assert len(params) == 5
    assert "extract-flat" in params.values()
    assert not any("parse_document" in name or "summarize" in name for name in params)
    program = replay(review_example, flat=True)
    assert isinstance(program.extract_facts, TypedModule)
    assert len(list(program.extract_facts.named_sub_modules())) == 1
    tree = review_example.describe_program(program)
    assert len(tree) == 5
    assert signature_names(tree) == {
        "ReviewSignature",
        "ExtractionSignature",
        "AssessmentSignature",
        "RuleSignature",
        "CombinationSignature",
    }
    assert not hasattr(program.extract_facts, "parse_document")
    assert not hasattr(program.extract_facts, "summarize")


@pytest.mark.parametrize("flat", [False, True])
def test_reference_fixed_trial_replay_matches_the_dataset_without_lm_calls(review_example, monkeypatch, flat):
    requests = []

    def refuse_request(self, request):
        requests.append(request)
        raise AssertionError("Deterministic document review must not request a provider")

    monkeypatch.setattr(StdlibTransport, "stream", refuse_request)
    program = replay(review_example, flat=flat)
    for example in review_example.dataset():
        prediction = program(**example.inputs())
        assert isinstance(prediction.facts, list)
        assert isinstance(prediction.violations, list)
        assert isinstance(prediction.approved, bool)
        assert review_example.metric(example, prediction) == 1.0
        assert prediction.approved is (len(prediction.violations) == 0)
    assert requests == []


def test_reference_policy_decisions_include_both_approvals_and_real_violations(review_example):
    examples = review_example.dataset()
    assert len(examples) == 5
    assert any(example.approved for example in examples)
    assert any(not example.approved for example in examples)
    program = replay(review_example)
    for example in examples:
        prediction = program(**example.inputs())
        assert set(prediction.violations) <= set(example.rules)
        assert all(rule.startswith(("require:", "forbid:")) for rule in example.rules)
        assert all(isinstance(fact, str) for fact in prediction.facts)


def test_metric_is_set_based_and_penalizes_incorrect_facts_violations_and_approval(review_example):
    example = review_example.dataset()[0]
    equivalent = dspy.Prediction(
        facts=list(reversed(example.facts)),
        violations=list(reversed(example.violations)),
        approved=example.approved,
    )
    incorrect = dspy.Prediction(facts=["fabricated"], violations=["require: fabricated"], approved=not example.approved)
    assert review_example.metric(example, equivalent) == 1.0
    assert 0.0 <= review_example.metric(example, incorrect) < 1.0


def test_first_summary_is_a_meaningfully_different_search_candidate(review_example):
    document = "Storage is encrypted. Logging is enabled."
    rules = ["require: encrypted", "forbid: logging"]
    full = replay(review_example)
    good = full(document=document, rules=rules)
    assert len(good.facts) == 2
    assert good.violations == ["forbid: logging"]
    assert good.approved is False
    params = dict(review_example.reference_parameters())
    summary_name = next(name for name, value in params.items() if value == "summary-all")
    params[summary_name] = "summary-first"
    first_only = replay(review_example, params=params)
    worse = first_only(document=document, rules=rules)
    target = dspy.Example(
        document=document, rules=rules, facts=good.facts, violations=good.violations, approved=good.approved
    ).with_inputs("document", "rules")
    assert review_example.metric(target, good) == 1.0
    assert review_example.metric(target, worse) < 1.0


@pytest.mark.parametrize(
    "original,alternative",
    [
        ("parse-sentences", "parse-lines"),
        ("rule-words", "rule-substring"),
        ("combine-all", "combine-first"),
    ],
)
def test_other_lossy_implementations_are_distinguished_by_independent_gold_targets(
    review_example, original, alternative
):
    params = dict(review_example.reference_parameters())
    name = next(name for name, value in params.items() if value == original)
    params[name] = alternative
    program = replay(review_example, params=params)
    examples = review_example.dataset()
    scores = [review_example.metric(example, program(**example.inputs())) for example in examples]
    assert sum(scores) < len(examples)


@pytest.mark.parametrize("flat_extraction", [False, True])
def test_batch_assessment_removes_both_individual_children_and_keeps_correctness(review_example, flat_extraction):
    params = {
        name: value
        for name, value in review_example.reference_parameters(flat=flat_extraction).items()
        if "check_individual_rule" not in name and "combine_results" not in name
    }
    assessment_name = next(name for name, value in params.items() if value == "assess-individual")
    params[assessment_name] = "assess-batch"
    program = replay(review_example, params=params)
    assert len(params) == (3 if flat_extraction else 5)
    assert len(list(program.assess_rules.named_sub_modules())) == 1
    assert not hasattr(program.assess_rules, "check_individual_rule")
    assert not hasattr(program.assess_rules, "combine_results")
    assert "RuleSignature" not in signature_names(review_example.describe_program(program))
    assert "CombinationSignature" not in signature_names(review_example.describe_program(program))
    assert all(
        review_example.metric(example, program(**example.inputs())) == 1.0 for example in review_example.dataset()
    )


def test_parent_candidate_changes_qualify_all_active_child_parameters(review_example):
    original = dict(review_example.reference_parameters())
    stale = dict(original, root="review-unique")
    optimizer = StructuralOptimizer(metric=review_example.metric, max_full_evals=1)
    with pytest.raises(ValueError):
        optimizer.reconstruct(review_example.ReviewDocument(), params=stale)
    changed = {name.replace("::review-pipeline", "::review-unique"): value for name, value in stale.items()}
    program = optimizer.reconstruct(review_example.ReviewDocument(), params=changed)
    assert isinstance(program, TypedModule)
    assert signature_names(review_example.describe_program(program)) == signature_names(
        review_example.describe_program(replay(review_example))
    )


def test_replay_leaves_original_baseline_hierarchy_and_objects_unchanged(review_example):
    student = review_example.ReviewDocument()
    original_extraction = student.extract_facts
    original_parser = original_extraction.parse_document
    original_assessment = student.assess_rules
    original_checker = original_assessment.check_individual_rule
    optimizer = StructuralOptimizer(metric=review_example.metric, max_full_evals=1)
    flat = optimizer.reconstruct(student, params=review_example.reference_parameters(flat=True))
    assert not hasattr(flat.extract_facts, "parse_document")
    assert student.extract_facts is original_extraction
    assert student.extract_facts.parse_document is original_parser
    assert student.assess_rules is original_assessment
    assert student.assess_rules.check_individual_rule is original_checker


@pytest.mark.parametrize("sampler", ["tpe", "random"])
def test_native_bounded_run_evaluates_hierarchical_and_flat_reference_configurations(review_example, sampler):
    result = review_example.run(budget=2, seed=7, sampler=sampler)
    assert result["best_score"] == 100.0
    assert result["metric_calls"] == 10
    assert len(result["portfolio"]) == 7
    assert all(len(ids) == 2 for ids in result["portfolio"].values())
    assert set(result["reference_replays"]) == {"hierarchical", "flat"}
    for name, expected_count in (("hierarchical", 7), ("flat", 5)):
        reference = result["reference_replays"][name]
        assert len(reference["params"]) == expected_count
        assert len(reference["tree"]) == expected_count
        assert reference["output"]["approved"] is True
        assert reference["output"]["violations"] == []
    trials = result["trials"]
    assert len(trials) == 2
    assert {"extract-hierarchical", "extract-flat"} <= {value for trial in trials for value in trial["params"].values()}
    assert result["prediction"]["approved"] is True
    assert result["prediction"]["violations"] == []
    assert result["best_tree"]


def test_cli_is_runnable_offline_and_returns_measured_json():
    repository = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-m", "examples.document_review", "--budget", "2", "--seed", "7", "--sampler", "random"],
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    assert result["best_score"] == 100.0
    assert result["metric_calls"] == 10
    assert len(result["trials"]) == 2
    assert len(result["reference_replays"]["hierarchical"]["params"]) == 7
    assert len(result["reference_replays"]["flat"]["params"]) == 5
