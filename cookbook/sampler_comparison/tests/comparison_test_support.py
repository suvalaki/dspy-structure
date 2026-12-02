"""Recipe-local native clients with deterministic HTTP replies, without timers."""

import json
import urllib.request

import dspy
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse

from dspy_structure_cookbook.settings import DecisionLMSettings, LMSettings, build_decision_lm, build_lm
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings


def settings(**kwargs):
    """Configure inert endpoints explicitly, without credential discovery."""
    values = {
        "task": LMSettings(model="offline-task", base_url="https://task.example/v1", seed=91, cache=False),
        "decision": DecisionLMSettings(model="offline-decision", base_url="https://decision.example", cache=False),
        "target_percent": 100,
        "trials": 3,
    }
    values.update(kwargs)
    return ComparisonSettings(**values)


def rows(prefix="selection", count=1):
    return [
        dspy.Example(
            context=f"{prefix.upper()}_PASSAGE_{index}: the countries agreed to a treaty.",
            question="Classify the main event.",
            answer="world",
            example_id=f"{prefix}-{index}",
        ).with_inputs("context", "question")
        for index in range(count)
    ]


class NativeProviderFactory:
    """Build native clients and intercept only their wire boundary."""

    def __init__(self, monkeypatch, *, statuses=None, probabilities=None, usage=True):
        self.statuses = list(statuses or [])
        self.probabilities, self.include_usage = probabilities, usage
        self.clients, self.configurations, self.closed = [], [], []
        self.requests, self.contexts, self.cache_states = [], [], []

        def forbidden(*args, **kwargs):
            raise AssertionError("Offline comparison cannot access real URLs or datasets")

        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        monkeypatch.setattr(urllib.request, "urlopen", forbidden)
        monkeypatch.setattr("dspy_structure_cookbook.data._load_dataset", forbidden)
        monkeypatch.setattr(StdlibTransport, "stream", self.stream)

    def __call__(self, configuration, *, callbacks=()):
        builder = build_decision_lm if isinstance(configuration, DecisionLMSettings) else build_lm
        client = builder(configuration, callbacks=callbacks)
        self.clients.append(client)
        self.configurations.append(configuration)
        close = client.close

        def close_owned():
            self.closed.append(client)
            close()

        client.close = close_owned
        return client

    def stream(self, request):
        payload = json.loads(request.body)
        semantic = request.url.startswith("https://decision.example")
        self.requests.append({"semantic": semantic, "payload": payload, "url": request.url})
        self.cache_states.append((dspy.cache.enable_disk_cache, dspy.cache.enable_memory_cache))
        status = self.statuses.pop(0) if self.statuses else 200
        if status != 200:
            body = {"error": {"message": "offline provider failure", "type": "server_error"}}
        elif semantic:
            assert request.url == "https://decision.example/v1/systemone"
            assert "messages" not in payload and "temperature" not in payload and "max_tokens" not in payload
            context = payload["state"]["inputs"]["evidence"]
            self.contexts.append(context)
            ids = [candidate["id"] for candidate in context["candidates"]]
            probabilities = (
                self.probabilities(context)
                if callable(self.probabilities)
                else self.probabilities
                if self.probabilities is not None
                else {name: float(name == ids[0]) for name in ids}
            )
            body = {
                "model": payload["model"],
                "answers": {
                    "selection": {
                        "type": "choice",
                        "choice": max(probabilities, key=probabilities.get),
                        "probabilities": probabilities,
                        "confidence": 1.0,
                    }
                },
            }
        else:
            assert request.url == "https://task.example/v1/chat/completions"
            content = {"answer": "world", "notes": "Countries agreed to a treaty.", "draft": "world"}
            body = {
                "id": "comparison-offline",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(content)},
                        "finish_reason": "stop",
                    }
                ],
            }
        if status == 200 and self.include_usage:
            body["usage"] = (
                {"input_tokens": 5, "output_tokens": 7}
                if semantic
                else {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
            )
        return TransportResponse(
            status=status,
            reason="OK" if status == 200 else "Unavailable",
            headers=[("Content-Type", "application/json"), ("Retry-After", "0")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(body).encode()]),
            release=lambda consumed: None,
        )
