"""Every HotpotQA task predictor uses bounded native structured output."""

import json
import logging

import dspy
import optuna
import pytest
from pydantic import ValidationError

from dspy_structure_cookbook_hotpotqa.data import load_data
from dspy_structure_cookbook_hotpotqa.portfolio import build_comparison


def schemas(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from schemas(item)
    elif isinstance(value, list):
        for item in value:
            yield from schemas(item)


def dereference(value, root):
    """Follow native Pydantic named-alias refs without weakening wire assertions."""
    while "$ref" in value:
        reference = value["$ref"]
        assert reference.startswith("#/")
        value = root
        for part in reference[2:].split("/"):
            value = value[part.replace("~1", "/").replace("~0", "~")]
    return value


@pytest.mark.parametrize("provider", ["openai", "ollama"])
@pytest.mark.parametrize("known_structured_support", [False, True])
@pytest.mark.parametrize(
    "architecture",
    [
        "all-raw-direct-none",
        "all-raw-cot-none",
        "all-facts-decomp-support",
        "all-raw-dual-redo",
        "all-sent-direct-critique",
    ],
)
def test_every_hotpot_predictor_sends_strict_bounded_object_schema_and_root_returns_official_pairs(
    hotpot_settings, native_providers, architecture, provider, known_structured_support, monkeypatch
):
    settings = hotpot_settings()
    settings = settings.model_copy(update={"task": settings.task.model_copy(update={"provider": provider})})
    if known_structured_support:
        # JSONAdapter regenerates its own response schema for a model whose
        # metadata advertises structured output. Bounds must survive that path,
        # as well as explicit response_format on unknown/local model metadata.
        monkeypatch.setattr(dspy.LM, "supported_params", property(lambda self: ["response_format"]))
        monkeypatch.setattr(dspy.LM, "supports_response_schema", property(lambda self: True))
    example = load_data(settings.data_file, selection_size=2, test_size=2, seed=3).selection[0]
    portfolio = build_comparison()
    program = portfolio.registry.build(portfolio.root_signature, optuna.trial.FixedTrial({"root": architecture}))
    client = native_providers(settings.task)
    try:
        with dspy.context(lm=client, adapter=dspy.JSONAdapter()):
            prediction = program(**example.inputs())
        assert prediction.answer == "New York City"
        assert prediction.supporting_facts == [("Biography", 0), ("City", 0)]
        assert native_providers.requests
        shapes = set()
        for url, payload in native_providers.requests:
            assert url.endswith("/v1/chat/completions")
            assert (
                payload["max_tokens" if provider == "ollama" else "max_completion_tokens"] == settings.task.max_tokens
            )
            output = payload["response_format"]
            assert output["type"] == "json_schema"
            schema_record = output["json_schema"]
            assert schema_record["strict"] is True
            schema = schema_record["schema"]
            assert all("prefixItems" not in item for item in schemas(schema))
            assert all(
                item.get("additionalProperties") is False for item in schemas(schema) if item.get("type") == "object"
            )
            fields = schema["properties"]
            shapes.add(tuple(sorted(fields)))
            assert set(schema["required"]) == set(fields)
            for field in ("supporting_facts", "final_supporting_facts"):
                if field not in fields:
                    continue
                citations = dereference(fields[field], schema)
                assert citations["type"] == "array" and citations["maxItems"] == 8
                item = dereference(citations["items"], schema)
                assert item["type"] == "object"
                assert set(item["properties"]) == set(item["required"]) == {"title", "sentence_index"}
                assert item["properties"]["sentence_index"]["type"] == "integer"
                assert item["properties"]["sentence_index"]["minimum"] == 0
            for field in ("answer", "final_answer", "reasoning", "facts", "first_question", "second_question"):
                if field in fields:
                    # Text is ordinary str. Named scalar aliases make native
                    # DSPy parse JSON-looking text such as "2005" a second time.
                    text = dereference(fields[field], schema)
                    assert text["type"] == "string"
                    assert "minLength" not in text and "maxLength" not in text
        if "-cot-" in architecture:
            assert ("answer", "reasoning", "supporting_facts") in shapes
        if "-decomp-" in architecture:
            assert {
                ("facts",),
                ("first_question", "second_question"),
                ("answer", "supporting_facts"),
                ("final_answer", "final_supporting_facts"),
            } <= shapes
        if architecture.endswith(("support", "critique")):
            assert ("final_answer", "final_supporting_facts") in shapes
    finally:
        client.close()


def test_native_schema_models_reject_old_tuple_shape_and_excess_citations():
    from dspy_structure_cookbook_hotpotqa.portfolio import Citation, CitedAnswer

    with pytest.raises(ValidationError):
        CitedAnswer.model_validate({"answer": "Paris", "supporting_facts": [["Paris", 0]]})
    with pytest.raises(ValidationError):
        CitedAnswer.model_validate(
            {"answer": "Paris", "supporting_facts": [{"title": "Paris", "sentence_index": 0}] * 9}
        )
    with pytest.raises(ValidationError):
        Citation(title="Paris", sentence_index=-1)
    assert (
        CitedAnswer.model_validate_json(
            json.dumps({"answer": "Paris", "supporting_facts": [{"title": "Paris", "sentence_index": 0}]})
        )
        .supporting_facts[0]
        .title
        == "Paris"
    )


@pytest.mark.parametrize("value", ["2005", "00123", "true", "null", "0.50"])
@pytest.mark.parametrize("known_structured_support", [False, True])
@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_all_native_predictors_preserve_json_looking_text_exactly_without_type_warnings(
    hotpot_settings, native_providers, monkeypatch, caplog, value, known_structured_support, provider
):
    from dspy_structure_cookbook_hotpotqa.portfolio import Citation

    settings = hotpot_settings()
    task = settings.task.model_copy(update={"provider": provider})
    if known_structured_support:
        monkeypatch.setattr(dspy.LM, "supported_params", property(lambda self: ["response_format"]))
        monkeypatch.setattr(dspy.LM, "supports_response_schema", property(lambda self: True))
    text_fields = ("answer", "final_answer", "reasoning", "facts", "first_question", "second_question")
    native_providers.text_values = dict.fromkeys(text_fields, value)
    portfolio = build_comparison()
    predictors = {}
    for architecture in (
        "all-raw-direct-none",
        "all-raw-cot-none",
        "all-facts-decomp-support",
        "all-raw-dual-redo",
        "all-sent-direct-critique",
    ):
        program = portfolio.registry.build(portfolio.root_signature, optuna.trial.FixedTrial({"root": architecture}))
        for _, predictor in program.named_predictors():
            predictors.setdefault(predictor.signature, predictor)
    input_values = {
        "question": "Where did the person grow up?",
        "evidence": 'TITLE "Biography"\nSENTENCE 0: The person grew up in New York City.',
        "passages": 'TITLE "Biography"\nSENTENCE 0: The person grew up in New York City.',
        "answer": "A fallible draft",
        "supporting_facts": [Citation(title="Biography", sentence_index=0)],
        "candidates": '[{"answer":"New York City"}]',
    }
    seen = set()
    client = native_providers(task)
    try:
        with (
            dspy.context(lm=client, adapter=dspy.JSONAdapter(), warn_on_type_mismatch=True),
            caplog.at_level(logging.WARNING, logger="dspy.predict.predict"),
        ):
            for signature, predictor in predictors.items():
                result = predictor(**{name: input_values[name] for name in signature.input_fields})
                for name in signature.output_fields:
                    if name in text_fields:
                        seen.add(name)
                        assert type(getattr(result, name)) is str
                        assert getattr(result, name) == value
        assert seen == set(text_fields)
        assert not [record for record in caplog.records if "Type mismatch" in record.getMessage()]
        assert native_providers.requests
        assert all(payload["response_format"]["type"] == "json_schema" for _, payload in native_providers.requests)
    finally:
        client.close()


@pytest.mark.parametrize("title", ["1984", "00123"])
def test_native_nested_citation_title_is_preserved_verbatim(hotpot_settings, native_providers, title):
    settings = hotpot_settings()
    task = settings.task.model_copy(update={"provider": "ollama"})
    native_providers.text_values = {"supporting_facts": [{"title": title, "sentence_index": 0}]}
    portfolio = build_comparison()
    program = portfolio.registry.build(
        portfolio.root_signature, optuna.trial.FixedTrial({"root": "all-raw-direct-none"})
    )
    client = native_providers(task)
    try:
        with dspy.context(lm=client, adapter=dspy.JSONAdapter()):
            result = program(question="Which book?", context=[(title, ["The book is a novel."])])
        assert result.supporting_facts == [(title, 0)]
        assert type(result.supporting_facts[0][0]) is str
        assert native_providers.requests[0][1]["response_format"]["type"] == "json_schema"
    finally:
        client.close()
