"""Explicit synthetic HTTP evidence for examples, never production sampling.

The native DSPy decision LM, System One request/response provider, Predict and rich Choice all
execute. Only the final HTTP transport is patched inside this context manager.
This is not a chat LM asked to generate confidence numbers: the fixture accepts
only native /v1/systemone requests and returns the decision response schema.
The fake response assigns uniform probability, ignores semantic content and
does not demonstrate a semantic model's quality or adaptation. Transport
patching is process-wide while active; run these examples sequentially.
"""

import json
from contextlib import contextmanager
from unittest.mock import patch

import dspy
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse


@contextmanager
def offline_decision_lm():
    """Yield a native decision LM and mocked-request records, without networking."""
    records = []

    def stream(transport, request):
        if not request.url.endswith("/v1/systemone"):
            raise RuntimeError("Offline example refuses all non-Jev HTTP requests.")
        payload = json.loads(request.body)
        labels = tuple(payload["questions"]["selection"]["criteria"])
        probabilities = dict.fromkeys(labels, 1.0 / len(labels))
        # DSPy's decision adapter preserves this typed evidence as a JSON
        # object. There is no application-encoded JSON string to decode here.
        evidence = payload["state"]["inputs"]["evidence"]
        history = evidence.get("history", [])
        records.append(
            {
                "candidate_ids": list(labels),
                "history_records": len(history),
                "evidence": evidence,
                "question": payload["questions"]["selection"],
            }
        )
        body = {
            "model": "jev-latest",
            "answers": {
                "selection": {
                    "type": "choice",
                    "choice": labels[0],
                    "confidence": 0.0,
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

    # Inert test credential is consumed only by the intercepted request builder.
    lm = dspy.LM("typesafe:jev-latest", engine="lm15", cache=False, num_retries=0, api_key="offline-example-only")
    assert lm.supports_decision_requests is True
    with patch.object(StdlibTransport, "stream", stream):
        try:
            yield lm, records
        finally:
            lm.close()
