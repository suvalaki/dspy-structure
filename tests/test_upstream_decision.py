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
        if request.url.endswith("/systemone"):
            body = {
                "model": "jev-latest",
                "answers": {
                    "selection": {
                        "type": "choice",
                        "choice": max(probabilities, key=probabilities.get),
                        "confidence": 0.8,
                        "probabilities": probabilities,
                    }
                },
            }
        else:
            evidence = {"probabilities": probabilities, "confidence": 0.8}
            if "response_format" in payload:
                content = json.dumps({"selection": evidence})
            else:
                content = "[[ ## selection ## ]]\n" + json.dumps(evidence) + "\n[[ ## completed ## ]]"
            body = {
                "id": "offline-response",
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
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


def provider_lm(route):
    """Build a real native LM with inert test-only credentials."""
    model = "typesafe:jev-latest" if route == "jev" else "openai/gpt-4o-mini"
    return dspy.LM(
        model,
        model_type="auto" if route == "jev" else "chat",
        engine="lm15",
        api_key="offline-test-only",
        cache=False,
        num_retries=0,
    )


@pytest.mark.parametrize("route", ["jev", "generative"])
def test_native_choice_provider_adapters(monkeypatch, route):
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
    lm = provider_lm(route)
    selector.set_lm(lm)
    task_lm = provider_lm("generative")
    try:
        with dspy.context(lm=task_lm, adapter=dspy.ChatAdapter()):
            result = selector(context="offline integration spike")
            assert dspy.settings.lm is task_lm
        assert result.selection.probabilities == {"a": 0.2, "b": 0.8}
        assert result.selection.value == "b"
        assert len(requests) == 1
        assert requests[0][0].endswith("/systemone" if route == "jev" else "/chat/completions")
    finally:
        lm.close()
        task_lm.close()


def test_choice_requires_output_description(monkeypatch):
    requests = install_provider_response(monkeypatch)
    candidate = Choice[("a", ""), ("b", "")]
    selector = dspy.Predict(dspy.Signature({"selection": (candidate, dspy.OutputField())}))
    lm = provider_lm("jev")
    selector.set_lm(lm)
    try:
        with pytest.raises(ValueError, match="requires an OutputField"):
            selector()
        assert requests == []
    finally:
        lm.close()
