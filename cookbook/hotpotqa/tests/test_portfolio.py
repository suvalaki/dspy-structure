"""Offline checks of actual nested construction and every authored architecture."""

import copy
import json

import dspy
import optuna
import pytest
from pydantic import ValidationError

from dspy_structure_cookbook_hotpotqa.portfolio import (
    AnswerStrategy,
    Citation,
    CitedAnswer,
    EvidencePreparation,
    ExtractedFacts,
    HotpotQA,
    ParagraphSelector,
    Pipeline,
    QuestionPlan,
    ReasonedAnswer,
    VerificationStrategy,
    VerifiedAnswer,
    VerifyAnswer,
    architecture_catalog,
    build_comparison,
    implementation_details,
    render_context,
)


@pytest.fixture
def predict_calls(monkeypatch):
    """Keep native Module/Predict calls and callbacks, replacing inference only."""
    calls = []

    def forward(predictor, **inputs):
        calls.append((predictor.signature.instructions, copy.deepcopy(inputs)))
        fields = predictor.signature.output_fields
        if "first_question" in fields:
            return dspy.Prediction(first_question="Who made Anchor?", second_question="Where was that person born?")
        if "facts" in fields:
            return dspy.Prediction(facts=inputs["passages"])
        if "final_answer" in fields:
            return dspy.Prediction(
                final_answer="revised", final_supporting_facts=[Citation(title="Anchor", sentence_index=1)]
            )
        answer = (
            "resolved"
            if "candidates" in inputs
            else "bridge-author"
            if inputs["question"] == "Who made Anchor?"
            else "draft"
        )
        result = {"answer": answer, "supporting_facts": [Citation(title="Anchor", sentence_index=1)]}
        if "reasoning" in fields:
            result["reasoning"] = "Only supplied evidence was used."
        return dspy.Prediction(**result)

    monkeypatch.setattr(dspy.Predict, "forward", forward)
    return calls


def context():
    return [
        ("Anchor", ["An irrelevant opening sentence.", "Anchor was made by Writer."]),
        ("Writer", ["Writer was born in City."]),
        *[(f"Distractor {index}", [f"Unrelated topic {index}."]) for index in range(8)],
    ]


def test_all_192_architectures_construct_and_execute(predict_calls):
    portfolio = build_comparison()
    catalog = architecture_catalog()
    assert len(catalog) == 192
    assert set(portfolio.architectures) == set(catalog)
    expected_types = (ParagraphSelector, EvidencePreparation, AnswerStrategy, VerificationStrategy)
    evidence = context()
    original = copy.deepcopy(evidence)
    for identifier, params in catalog.items():
        trial = optuna.trial.FixedTrial({"root": identifier})
        program = portfolio.registry.build(HotpotQA, trial)
        assert type(program) is Pipeline
        children = (program.select, program.prepare, program.answer, program.verify)
        assert tuple(type(child) for child in children) == expected_types
        strategies = identifier.split("-")
        assert [child.strategy for child in children] == strategies
        assert dict(portfolio.architectures[identifier]) == params
        assert trial.params == {"root": identifier}
        # Replay constructs fresh predictors with the exact same nested choices.
        replay = portfolio.component_registry.build(HotpotQA, optuna.trial.FixedTrial(dict(params)))
        assert [getattr(replay, slot).strategy for slot in ("select", "prepare", "answer", "verify")] == strategies
        assert replay.answer is not program.answer
        start = len(predict_calls)
        result = program(question="Where was the maker of Anchor born?", context=evidence)
        select, prepare, answer, verify = strategies
        expected_calls = (
            (prepare == "facts")
            + {"direct": 1, "cot": 1, "decomp": 4, "dual": 3}[answer]
            + {"none": 0, "support": 1, "critique": 1, "redo": 2}[verify]
        )
        assert len(predict_calls) - start == expected_calls
        assert result.supporting_facts == [("Anchor", 1)]
        assert result.answer == (
            "revised"
            if verify in {"support", "critique"}
            else "resolved"
            if verify == "redo" or answer in {"decomp", "dual"}
            else "draft"
        )
        assert evidence == original
        assert select in {"all", "top4", "top6", "hop"}
    # Native task inputs expose only question/context; labels remain evaluation data.
    assert set(HotpotQA.input_fields) == {"question", "context"}
    assert set(HotpotQA.output_fields) == {"answer", "supporting_facts"}
    assert all("gold" not in inputs and "expected_answer" not in inputs for _, inputs in predict_calls)


@pytest.mark.parametrize("strategy, count", [("all", 10), ("top4", 4), ("top6", 6), ("hop", 4)])
def test_evidence_selection_is_deterministic_fresh_and_original_order(strategy, count):
    paragraphs = context()
    selector = ParagraphSelector(strategy)
    first = selector(question="Where was the maker of Anchor born?", context=paragraphs).paragraphs
    second = selector(question="Where was the maker of Anchor born?", context=paragraphs).paragraphs
    assert first == second
    assert len(first) == count
    indices = [next(index for index, paragraph in enumerate(paragraphs) if paragraph[0] == title) for title, _ in first]
    assert indices == sorted(indices)
    assert ("Anchor", ["An irrelevant opening sentence.", "Anchor was made by Writer."]) in first
    first[0][1].append("Mutation must not alter caller data.")
    assert "Mutation must not alter caller data." not in paragraphs[indices[0]][1]


@pytest.mark.parametrize("strategy", ["all", "top4", "top6", "hop"])
def test_selection_handles_empty_and_short_context(strategy):
    assert ParagraphSelector(strategy)(question="No matches", context=[]).paragraphs == []
    assert ParagraphSelector(strategy)(question="No matches", context=[("Title", [])]).paragraphs == [("Title", [])]


def test_two_hop_selection_expands_from_first_hop_without_gold():
    paragraphs = [
        ("Question match", ["Anchor's author is Silvermist."]),
        ("Other question match", ["Anchor has a preface."]),
        ("Noisy one", ["Unrelated nouns."]),
        ("Noisy two", ["Different subjects."]),
        ("Silvermist", ["Silvermist was born in Moonhaven."]),
        ("Noisy three", ["Other irrelevant matter."]),
    ]
    selected = ParagraphSelector("hop")(question="Who wrote Anchor?", context=paragraphs).paragraphs
    assert "Silvermist" in [title for title, _ in selected]
    assert len(selected) == 4


def test_sentence_selection_preserves_source_indices_and_bounds():
    paragraphs = [("Title", [f"No relevance {index}." for index in range(20)] + ["The rare target phrase."])]
    result = EvidencePreparation("sent")(question="rare target", paragraphs=paragraphs).evidence
    assert 'TITLE "Title"' in result
    assert "SENTENCE 20: The rare target phrase." in result
    assert len([line for line in result.splitlines() if line.startswith("SENTENCE ")]) == 12
    assert "SENTENCE 0:" in result
    assert "SENTENCE 12:" not in result
    assert EvidencePreparation("sent")(question="anything", paragraphs=[]).evidence == ""
    assert (
        render_context([("Second title", ["one", "two"])]) == 'TITLE "Second title"\nSENTENCE 0: one\nSENTENCE 1: two'
    )


def test_decomposition_passes_fallible_first_hop_and_resolves_original_question(predict_calls):
    strategy = AnswerStrategy("decomp")
    evidence = 'TITLE "Anchor"\nSENTENCE 1: Source text'
    strategy(question="Original multi-hop question", evidence=evidence)
    assert len(predict_calls) == 4
    _, first = predict_calls[1]
    _, second = predict_calls[2]
    _, resolution = predict_calls[3]
    assert first["question"] == "Who made Anchor?"
    assert "Fallible first-hop answer" in second["evidence"]
    assert "bridge-author" in second["evidence"]
    assert resolution["question"] == "Original multi-hop question"
    assert resolution["evidence"] == evidence
    assert json.loads(resolution["candidates"])[0]["supporting_facts"] == [{"title": "Anchor", "sentence_index": 1}]


def test_independent_answer_and_verifier_receive_no_previous_draft(predict_calls):
    evidence = 'TITLE "Anchor"\nSENTENCE 1: Source text'
    AnswerStrategy("dual")(question="Question", evidence=evidence)
    assert len(predict_calls) == 3
    assert predict_calls[0][1] == predict_calls[1][1]
    assert predict_calls[0][0] != predict_calls[1][0]
    predict_calls.clear()
    result = VerificationStrategy("redo")(
        question="Question",
        evidence=evidence,
        answer="old draft",
        supporting_facts=[Citation(title="Anchor", sentence_index=0)],
    )
    assert "answer" not in predict_calls[0][1]
    assert "supporting_facts" not in predict_calls[0][1]
    assert json.loads(predict_calls[1][1]["candidates"])[0] == {
        "answer": "old draft",
        "supporting_facts": [{"title": "Anchor", "sentence_index": 0}],
    }
    assert result.final_answer == "resolved"


def test_title_headings_are_quoted_without_mixing_in_sentence_ids():
    title = 'A title with "quotes" and #7'
    rendered = render_context([(title, ["First", "Second"]), ("Next", ["Third"])])
    headings = [line.removeprefix("TITLE ") for line in rendered.splitlines() if line.startswith("TITLE ")]
    assert [json.loads(heading) for heading in headings] == [title, "Next"]
    assert rendered.count("SENTENCE 0:") == 2
    assert "SENTENCE 1: Second" in rendered


def test_root_converts_named_citations_without_repair_or_gold_lookup(monkeypatch):
    def forward(predictor, **inputs):
        return dspy.Prediction(answer="draft", supporting_facts=[Citation(title=" Wrong title#6 ", sentence_index=900)])

    monkeypatch.setattr(dspy.Predict, "forward", forward)
    portfolio = build_comparison()
    program = portfolio.registry.build(HotpotQA, optuna.trial.FixedTrial({"root": "all-raw-direct-none"}))
    result = program(question="Question", context=context())
    # Invalid source membership is deliberately an evaluation failure, never an
    # opportunity to infer the correct title, strip suffixes or recover from gold.
    assert result.supporting_facts == [(" Wrong title#6 ", 900)]


@pytest.mark.parametrize(
    "model, payload",
    [
        (Citation, {"title": "Title", "sentence_index": -1}),
        (Citation, {"title": "Title", "sentence_index": "0"}),
        (Citation, {"title": "Title", "sentence_index": 0, "extra": "discard me"}),
        (CitedAnswer, {"answer": "answer", "supporting_facts": [["Title", 0]]}),
        (CitedAnswer, {"answer": "answer", "supporting_facts": [{"title": "Title", "sentence_index": 0}] * 9}),
        (
            VerifiedAnswer,
            {"final_answer": "answer", "final_supporting_facts": [{"title": "Title", "sentence_index": 0}] * 9},
        ),
    ],
)
def test_native_response_schemas_reject_unbounded_citations_or_legacy_outputs(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_all_task_predictors_declare_native_bounded_schema():
    portfolio = build_comparison()
    for identifier in portfolio.architectures:
        program = portfolio.registry.build(HotpotQA, optuna.trial.FixedTrial({"root": identifier}))
        for _, predictor in program.named_predictors():
            response = predictor.config["response_format"]
            schema = response.model_json_schema()
            assert schema["additionalProperties"] is False
            assert set(schema["properties"]) == set(predictor.signature.output_fields)
            for field in ("supporting_facts", "final_supporting_facts"):
                if field in schema["properties"]:
                    assert schema["$defs"]["Citations"]["maxItems"] == 8
                    assert "prefixItems" not in json.dumps(schema)
        if program.answer.strategy == "cot":
            assert list(program.answer.answer.signature.output_fields) == [
                "reasoning",
                "answer",
                "supporting_facts",
            ]
            assert program.answer.answer.config["response_format"] is ReasonedAnswer
            assert ReasonedAnswer.model_json_schema()["properties"]["reasoning"] == {
                "title": "Reasoning",
                "type": "string",
            }
    assert CitedAnswer(answer="x" * 1000, supporting_facts=[]).answer == "x" * 1000


@pytest.mark.parametrize("text", ["2005", "00123", "true", "null", "0.50"])
def test_scalar_text_uses_plain_native_strings_without_character_caps(text):
    responses = (
        (CitedAnswer, {"answer": text, "supporting_facts": []}),
        (ReasonedAnswer, {"reasoning": text, "answer": text, "supporting_facts": []}),
        (VerifiedAnswer, {"final_answer": text, "final_supporting_facts": []}),
        (ExtractedFacts, {"facts": text}),
        (QuestionPlan, {"first_question": text, "second_question": text}),
    )
    for response, payload in responses:
        result = response.model_validate(payload)
        for name, value in payload.items():
            if isinstance(value, str):
                assert response.model_fields[name].annotation is str
                assert getattr(result, name) == text
                schema = response.model_json_schema()["properties"][name]
                assert schema["type"] == "string"
                assert "minLength" not in schema and "maxLength" not in schema
    assert ReasonedAnswer(reasoning="x" * 2000, answer="", supporting_facts=[]).reasoning == "x" * 2000
    assert VerifyAnswer.input_fields["supporting_facts"].annotation == list[Citation]


def test_catalog_metadata_is_complete_read_only_and_reproducible():
    portfolio = build_comparison()
    second = build_comparison()
    assert portfolio.fingerprint == second.fingerprint
    assert len(portfolio.fingerprint) == 64
    details = implementation_details()
    used = {value for params in architecture_catalog().values() for value in params.values()}
    assert used <= set(details)
    assert all(details[value]["mechanism"] for value in used)
    assert details["facts"]["bound_prompts"]
    assert details["dual"]["bound_prompts"] != details["direct"]["bound_prompts"]
    with pytest.raises(TypeError):
        portfolio.architectures["new"] = {}
    with pytest.raises(TypeError):
        portfolio.architectures[next(iter(portfolio.architectures))]["root"] = "other"
    details["direct"]["mechanism"] = "changed"
    assert implementation_details()["direct"]["mechanism"] != "changed"
