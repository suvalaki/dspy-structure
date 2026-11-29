"""Small explicit configuration helpers for the native DSPy OpenRouter route."""

import json
import os
import re
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import dspy
from dotenv import dotenv_values
from pydantic import SecretStr

from dspy_structure_cookbook.settings import LMSettings, build_lm

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
DECISION_MODEL = "openai/gpt-4.1-mini"
HF_REPOSITORY = "Qwen/Qwen2.5-3B-Instruct-GGUF"
HF_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
HF_MODEL_SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
TASK_MODEL = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"


@contextmanager
def ollama_capability_origin(origin: str):
    """Align native LiteLLM model-info probes with the explicit task endpoint.

    DSPy 3.5's LiteLLM capability lookup does not forward LM.api_base. For an
    unknown Hugging Face tag, LiteLLM instead reads its standard OLLAMA_API_BASE
    setting. Scope that noncredential setting to this sequential CLI run and
    restore it on exit. No key is copied into process settings.
    """
    # LiteLLM's default development mode also auto-loads arbitrary .env files.
    # Production mode leaves credentials under this recipe's explicit loader.
    settings = {"OLLAMA_API_BASE": origin, "LITELLM_MODE": "PRODUCTION"}
    previous = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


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


def load_key(env_file: Path) -> str:
    """Read the explicitly selected dotenv file, falling back to process settings.

    This neither changes os.environ nor exposes a key in CLI arguments, reports
    or exceptions. No parent-directory search or import-time loading occurs.
    """
    values = dotenv_values(env_file, interpolate=False) if env_file.is_file() else {}
    key = values.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Set OPENAI_API_KEY to an OpenRouter key in --env-file or the process environment")
    return key.strip()


def decision_lm(key: str, *, model: str = DECISION_MODEL, callbacks=()) -> dspy.LM:
    """Use native LM15's OpenAI-compatible route at the fixed OpenRouter origin.

    The leading openai/ selects DSPy's transport; the remaining model slug is
    sent to OpenRouter. The task model receives only a local Ollama placeholder
    credential, never this key. Selector responses are not cached for this study.
    """
    return build_lm(
        LMSettings(
            model=model,
            base_url=OPENROUTER_BASE,
            api_key=SecretStr(key),
            temperature=0,
            max_tokens=384,
            seed=None,
            num_retries=0,
            timeout=90,
            cache=False,
        ),
        callbacks=callbacks,
    )
