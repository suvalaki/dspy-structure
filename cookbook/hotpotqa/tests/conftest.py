"""Recipe-local offline clients and isolated native caches; no live endpoints."""

import json
import socket

import dotenv
import dotenv.main
import dspy
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse

from dspy_structure_cookbook.settings import DecisionLMSettings, build_decision_lm
from dspy_structure_cookbook_hotpotqa.clients import build_task_lm
from dspy_structure_cookbook_hotpotqa.settings import HotpotSettings, TaskLMSettings


@pytest.fixture(autouse=True)
def isolated_native_cache(monkeypatch):
    previous = dspy.cache
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        yield
    finally:
        current = dspy.cache
        close = getattr(getattr(current, "disk_cache", None), "close", None)
        if current is not previous and callable(close):
            close()
        dspy.cache = previous


@pytest.fixture(autouse=True)
def no_network_or_credentials(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("HotpotQA offline tests cannot access network, credentials or dotenv")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    for module in (dotenv, dotenv.main):
        for name in ("dotenv_values", "find_dotenv", "load_dotenv"):
            monkeypatch.setattr(module, name, forbidden)


@pytest.fixture
def hotpot_settings(tmp_path):
    rows = [
        {
            "_id": f"qa-{index}",
            "question": f"Where did person {index} grow up?",
            "answer": "New York City",
            "context": [["Biography", [f"Person {index} grew up in New York City."]], ["City", ["It is in the USA."]]],
            "supporting_facts": [["Biography", 0], ["City", 0]],
            "type": "bridge" if index % 2 else "comparison",
        }
        for index in range(12)
    ]
    data = tmp_path / "data.json"
    data.write_text(json.dumps(rows), encoding="utf-8")

    def configured(**changes):
        values = {
            "run": True,
            "data_file": data,
            "output": tmp_path / "output",
            "cache_dir": tmp_path / "cache",
            "task": TaskLMSettings(model="hotpot-offline-task", base_url="https://task.example/v1", cache=True),
            "decision": DecisionLMSettings(
                model="hotpot-offline-decision", base_url="https://decision.example", cache=False
            ),
            # Workflow tests use one explicit member; ensemble-specific tests
            # override this while production settings default to eight.
            "ensemble": {"n": 1},
            "seeds": [3],
            "trials": 2,
            "selection_size": 2,
            "test_size": 2,
        }
        values.update(changes)
        return HotpotSettings(**values)

    return configured


class NativeProviders:
    """Preserve native DSPy/LM15 translation while replacing only HTTP bytes."""

    def __init__(self, monkeypatch):
        self.requests, self.clients, self.closed = [], [], []
        self.statuses = []
        self.task_content = None
        self.text_values = {}
        self.decision_probabilities = None
        monkeypatch.setattr(StdlibTransport, "stream", self.stream)

    def __call__(self, config):
        client = build_decision_lm(config) if isinstance(config, DecisionLMSettings) else build_task_lm(config)
        self.clients.append(client)
        close = client.close

        def tracked_close():
            self.closed.append(client)
            close()

        client.close = tracked_close
        return client

    def stream(self, request):
        payload = json.loads(request.body)
        decision = request.url.startswith("https://decision.example")
        self.requests.append((request.url, payload))
        assert not dspy.cache.enable_disk_cache
        status = self.statuses.pop(0) if self.statuses else 200
        if status != 200:
            body = {"error": {"message": "offline failure", "type": "server_error"}}
        elif decision:
            assert request.url == "https://decision.example/v1/systemone"
            assert "messages" not in payload
            choices = list(payload["questions"]["selection"]["criteria"])
            probabilities = (
                self.decision_probabilities(choices)
                if self.decision_probabilities is not None
                else {choice: float(choice == choices[0]) for choice in choices}
            )
            body = {
                "model": payload["model"],
                "answers": {
                    "selection": {
                        "type": "choice",
                        "choice": choices[0],
                        "probabilities": probabilities,
                        "confidence": 1.0,
                    }
                },
            }
        else:
            assert request.url == "https://task.example/v1/chat/completions"
            content = {
                "answer": "New York City",
                "supporting_facts": [
                    {"title": "Biography", "sentence_index": 0},
                    {"title": "City", "sentence_index": 0},
                ],
                "final_answer": "New York City",
                "final_supporting_facts": [
                    {"title": "Biography", "sentence_index": 0},
                    {"title": "City", "sentence_index": 0},
                ],
                "reasoning": "The cited biography names the city, whose article supplies the location.",
                "facts": 'TITLE "Biography"\nSENTENCE 0: Person grew up in New York City.\nTITLE "City"\nSENTENCE 0: It is in the USA.',
                "first_question": "Where did the person grow up?",
                "second_question": "Where is the city?",
            }
            content.update(self.text_values)
            schema = payload.get("response_format", {}).get("json_schema", {}).get("schema", {})
            if schema.get("properties"):
                content = {key: content[key] for key in schema["properties"]}
            body = {
                "id": "hotpot-offline",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(content) if self.task_content is None else self.task_content,
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        return TransportResponse(
            status=status,
            reason="OK" if status == 200 else "Unavailable",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(body).encode()]),
            release=lambda consumed: None,
        )


@pytest.fixture
def native_providers(monkeypatch):
    return NativeProviders(monkeypatch)
