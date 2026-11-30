"""Native decision settings cannot silently select a chat probability route."""

import dspy
import pytest
from cookbook_shared_test_support import install_provider_response
from dspy.experimental import Choice
from pydantic import ValidationError

from dspy_structure_cookbook.settings import DecisionLMSettings, LMSettings, build_decision_lm, build_lm


def test_native_builder_sends_typed_local_decisions_with_an_arbitrary_model_id(monkeypatch):
    requests = install_provider_response(monkeypatch, {"a": 0.25, "b": 0.75})
    configuration = DecisionLMSettings(model="installed-local-decision", base_url="http://127.0.0.1:11434/")
    callback = dspy.utils.callback.BaseCallback()
    lm = build_decision_lm(configuration, callbacks=[callback])
    try:
        assert lm.supports_decision_requests is True
        assert lm.callbacks == [callback]
        signature = dspy.Signature(
            {
                "context": (str, dspy.InputField()),
                "selection": (Choice[("a", "First"), ("b", "Second")], dspy.OutputField(desc="Choose a strategy.")),
            }
        )
        predictor = dspy.Predict(signature)
        predictor.set_lm(lm)
        result = predictor(context="Fixed offline objective and prior trial scores")
        assert result.selection.probabilities == {"a": 0.25, "b": 0.75}
        assert len(requests) == 1
        url, payload = requests[0]
        assert url == "http://127.0.0.1:11434/v1/systemone"
        assert payload["model"] == "installed-local-decision"
        assert payload["questions"]["selection"]["criteria"] == {"a": "First", "b": "Second"}
        assert payload["state"]["inputs"]["context"].startswith("Fixed offline objective")
        assert not {"messages", "temperature", "max_tokens", "seed"}.intersection(payload)
        public = configuration.public_metadata()
        assert public["generation"]["protocol"] == "systemone"
        assert not {"temperature", "max_tokens", "seed", "api_key"}.intersection(public["generation"])
    finally:
        lm.close()


@pytest.mark.parametrize("field,value", [("temperature", 0), ("max_tokens", 10), ("seed", 7)])
def test_decision_settings_reject_text_generation_controls(field, value):
    with pytest.raises(ValidationError, match="Extra inputs"):
        DecisionLMSettings(**{field: value})


@pytest.mark.parametrize("path", ["/v1", "/v1/systemone", "/chat/completions"])
def test_decision_settings_require_an_origin_to_prevent_wrong_endpoint_paths(path):
    with pytest.raises(ValidationError, match="service origin"):
        DecisionLMSettings(base_url="http://127.0.0.1:11434" + path)


def test_task_and_decision_builders_reject_the_other_configuration_type(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Wrong settings must fail before client construction")

    monkeypatch.setattr(dspy, "LM", forbidden)
    with pytest.raises(TypeError, match="DecisionLMSettings"):
        build_decision_lm(LMSettings())
    with pytest.raises(TypeError, match="Chat clients require LMSettings"):
        build_lm(DecisionLMSettings())
