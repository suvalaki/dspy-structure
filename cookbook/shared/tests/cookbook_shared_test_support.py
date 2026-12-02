"""Test-only deterministic native portfolio shared by the application tests."""

import dspy

from dspy_structure import Registry, TypedModule
from dspy_structure_cookbook.common import Recipe


class RootContract(dspy.Signature):
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class ChildContract(dspy.Signature):
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class YesChild(TypedModule[ChildContract]):
    def forward(self, context, question):
        return dspy.Prediction(answer="yes")


class Direct(TypedModule[RootContract]):
    def forward(self, context, question):
        return dspy.Prediction(answer="no")


class Decomposed(TypedModule[RootContract]):
    def __init__(self):
        super().__init__()
        self.child = YesChild()

    def forward(self, context, question):
        return self.child(context=context, question=question)


class Reviewed(TypedModule[RootContract]):
    def __init__(self):
        super().__init__()
        self.draft = YesChild()
        self.review = YesChild()

    def forward(self, context, question):
        self.draft(context=context, question=question)
        return self.review(context=context, question=question)


def examples(split, size=3):
    return [
        dspy.Example(
            context="Fixture passage",
            question=f"Fixture question {index}",
            answer="yes",
            gold_answers=["yes"],
            example_id=f"{split}-{index}",
            source_split=split,
        ).with_inputs("context", "question")
        for index in range(size)
    ]


def recipe_with_metric(metric):
    registry = Registry()
    for component_id, module_class in (("direct", Direct), ("decomposed", Decomposed), ("reviewed", Reviewed)):
        registry.register(RootContract, module_class, id=component_id)
        registry.adapter(component_id)(lambda build, cls=module_class: cls())
    return Recipe(
        name="boolq",
        title="Offline fixture portfolio",
        registry=registry,
        root_signature=RootContract,
        metric=metric,
        metric_name="Accuracy percent",
        references={name: {"root": name} for name in ("direct", "decomposed", "reviewed")},
        topology={"direct": "direct", "decomposed": "root -> child", "reviewed": "root -> draft/review"},
    )


def install_provider_response(monkeypatch, probabilities):
    """Intercept native System One HTTP without importing another project's tests."""
    import json

    from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse

    requests = []

    def stream(self, request):
        payload = json.loads(request.body)
        requests.append((request.url, payload))
        assert request.url.endswith("/v1/systemone")
        effective = probabilities(payload) if callable(probabilities) else probabilities
        body = {
            "model": payload["model"],
            "answers": {
                "selection": {
                    "type": "choice",
                    "choice": max(effective, key=effective.get),
                    "confidence": 0.8,
                    "probabilities": effective,
                }
            },
            "usage": {"input_tokens": 3, "output_tokens": 4},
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
    """Build a native decision client with explicit inert local configuration."""
    return dspy.LM(
        "typesafe:offline-decision",
        model_type="auto",
        api_base="http://127.0.0.1:11434",
        engine="lm15",
        api_key="offline-test-only",
        cache=False,
        num_retries=0,
    )
