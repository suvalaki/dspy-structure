"""Retained compatibility spikes at the actual HTTP provider boundary."""

import json

import dspy
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse
from dspy.experimental import Choice


def install_provider_response(monkeypatch, probabilities=None):
    """Intercept HTTP bytes while preserving native LM, provider and adapters."""
    probabilities = probabilities if probabilities is not None else {"a": 0.2, "b": 0.8}
    requests = []

    def stream(self, request):
        payload = json.loads(request.body)
        requests.append((request.url, payload))
        assert request.url == "http://127.0.0.1:11434/v1/systemone"
        assert "messages" not in payload
        assert payload["questions"]["selection"]["type"] == "choice"
        body = {
            "model": payload["model"],
            "answers": {
                "selection": {
                    "type": "choice",
                    "choice": max(probabilities, key=probabilities.get),
                    "confidence": 0.8,
                    "probabilities": probabilities,
                }
            },
        }
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(body).encode()]),
            release=lambda consumed: None,
        )

    monkeypatch.setattr(StdlibTransport, "stream", stream)
    return requests


def provider_lm():
    """Build the native decision protocol, with intercepted local HTTP transport."""
    return dspy.LM(
        "typesafe:offline-decision",
        model_type="auto",
        engine="lm15",
        api_base="http://127.0.0.1:11434",
        api_key="offline-test-only",
        cache=False,
        num_retries=0,
    )


def chat_lm():
    """Construct an ordinary chat client for task-context and rejection tests."""
    return dspy.LM(
        "openai/offline-task",
        model_type="chat",
        engine="lm15",
        api_base="http://127.0.0.1:11434/v1",
        api_key="offline-test-only",
        cache=False,
        num_retries=0,
    )


def test_native_choice_provider_adapter(monkeypatch):
    requests = install_provider_response(monkeypatch)
    candidate = Choice[("a", ""), ("b", "")]
    signature = dspy.Signature(
        {
            "context": (str, dspy.InputField()),
            "selection": (candidate, dspy.OutputField(desc="Choose implementation.")),
        },
        "Choose using the supplied evidence.",
    )
    selector = dspy.Predict(signature)
    lm = provider_lm()
    selector.set_lm(lm)
    task_lm = chat_lm()
    try:
        with dspy.context(lm=task_lm, adapter=dspy.ChatAdapter()):
            result = selector(context="offline integration spike")
            assert dspy.settings.lm is task_lm
        assert result.selection.probabilities == {"a": 0.2, "b": 0.8}
        assert result.selection.value == "b"
        assert len(requests) == 1
        assert requests[0][0].endswith("/v1/systemone")
    finally:
        lm.close()
        task_lm.close()


def test_choice_requires_output_description(monkeypatch):
    requests = install_provider_response(monkeypatch)
    candidate = Choice[("a", ""), ("b", "")]
    selector = dspy.Predict(dspy.Signature({"selection": (candidate, dspy.OutputField())}))
    lm = provider_lm()
    selector.set_lm(lm)
    try:
        with pytest.raises(ValueError, match="requires an OutputField"):
            selector()
        assert requests == []
    finally:
        lm.close()
