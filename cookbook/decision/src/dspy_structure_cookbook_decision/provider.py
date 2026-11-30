"""Historical task-model identity and an explicit opt-in verification helper."""

import json
import re
import urllib.request
from typing import cast

DECISION_BASE = "http://127.0.0.1:11434"
DECISION_MODEL = "decision-model"
HF_REPOSITORY = "Qwen/Qwen2.5-3B-Instruct-GGUF"
HF_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
HF_MODEL_SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
TASK_MODEL = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"


def verify_task_model(origin: str) -> str:
    """Require the exact GGUF blob from the pinned Hugging Face revision.

    Ollama's tag/manifest digest alone does not establish the underlying model
    file. The expected SHA256 is Hugging Face's LFS content identifier for
    qwen2.5-3b-instruct-q4_k_m.gguf at HF_REVISION (2,104,932,768 bytes).
    """
    request = urllib.request.Request(
        origin.rstrip("/") + "/api/show",
        data=json.dumps({"model": TASK_MODEL}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        modelfile = json.load(response).get("modelfile", "")
    match = re.search(r"(?m)^FROM .*sha256[:-]([a-f0-9]{64})\s*$", modelfile) if isinstance(modelfile, str) else None
    if match is None or match.group(1) != HF_MODEL_SHA256:
        raise ValueError("Installed task model does not match the pinned Hugging Face GGUF SHA256")
    return cast(str, match.group(1))
