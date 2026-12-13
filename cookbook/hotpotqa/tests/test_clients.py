"""Native provider selection must preserve the server's output-token limit."""

import json

import dspy
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse
from pydantic import SecretStr, ValidationError

from dspy_structure_cookbook.settings import LMSettings
from dspy_structure_cookbook_hotpotqa.clients import build_task_lm
from dspy_structure_cookbook_hotpotqa.settings import TaskLMSettings


@pytest.mark.parametrize("provider,field", [("openai", "max_completion_tokens"), ("ollama", "max_tokens")])
@pytest.mark.parametrize("seed,key", [(7, None), (None, SecretStr("offline-explicit-key"))])
def test_native_provider_spells_limit_correctly_without_changing_endpoint_or_raw_model(
    monkeypatch, provider, field, seed, key
):
    requests = []

    def stream(self, request):
        body = json.loads(request.body)
        requests.append((request.url, dict(request.headers), body))
        result = {
            "id": "hotpot-token-bound-offline",
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"answer":"offline"}'},
                    "finish_reason": "stop",
                }
            ],
        }
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(result).encode()]),
            release=lambda consumed: None,
        )

    monkeypatch.setattr(StdlibTransport, "stream", stream)
    settings = TaskLMSettings(
        provider=provider,
        model="qwen2.5:3b",
        base_url="https://task.example/v1",
        max_tokens=1024,
        cache=False,
        num_retries=0,
        seed=seed,
        api_key=key,
    )
    client = build_task_lm(settings)
    try:
        with dspy.context(lm=client, adapter=dspy.JSONAdapter()):
            assert dspy.Predict("question -> answer")(question="Offline cap proof").answer == "offline"
        assert client.model == provider + "/qwen2.5:3b"
        assert len(requests) == 1
        url, headers, body = requests[0]
        assert url == "https://task.example/v1/chat/completions"
        assert body["model"] == "qwen2.5:3b" and body[field] == 1024
        assert ("max_tokens" in body) is (provider == "ollama")
        assert ("max_completion_tokens" in body) is (provider == "openai")
        assert "provider" not in body
        if seed is None:
            assert "seed" not in body
        else:
            assert body["seed"] == seed
        credential = next(value for name, value in headers.items() if name.casefold() == "authorization")
        assert credential == "Bearer " + (key.get_secret_value() if key is not None else "cookbook-no-key")
    finally:
        client.close()


def test_task_builder_requires_explicit_typed_provider_settings():
    with pytest.raises(TypeError, match="TaskLMSettings"):
        build_task_lm(LMSettings())
    with pytest.raises(ValidationError):
        TaskLMSettings(provider="unknown")
