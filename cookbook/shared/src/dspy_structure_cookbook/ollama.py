"""Explicit optional Ollama administration, never required by generic execution."""

import json
import urllib.request
from urllib.parse import urlsplit

from dspy_structure_cookbook.reporting import EnvironmentMetadata


def ollama_metadata(base_url: str, model: str) -> EnvironmentMetadata:
    """Check an explicitly chosen Ollama endpoint and reject cloud-backed tags.

    Args:
        base_url: Ollama origin, optionally ending in /v1.
        model: Exact installed local model tag.

    Returns:
        JSON-compatible server version and installed model identity.
    """
    origin = base_url.rstrip("/").removesuffix("/v1")
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("base_url must be an HTTP(S) Ollama origin")

    def get(route):
        with urllib.request.urlopen(origin + route, timeout=15) as response:
            return json.load(response)

    models = get("/api/tags")["models"]
    record = next((item for item in models if item.get("name") == model), None)
    if record is None:
        raise ValueError(f"Local model {model!r} is not installed; pull it with Ollama first")
    if record.get("remote_model") or record.get("remote_host") or model.endswith(":cloud"):
        raise ValueError("Cookbook measurements require a downloaded local model, not a cloud tag")
    return {"origin": origin, "server_version": get("/api/version")["version"], "model": record}
