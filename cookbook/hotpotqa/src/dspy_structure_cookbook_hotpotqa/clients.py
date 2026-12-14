"""Use DSPy's existing native provider dialects without a transport wrapper."""

import dspy

from dspy_structure_cookbook_hotpotqa.settings import TaskLMSettings


def build_task_lm(settings: TaskLMSettings) -> dspy.LM:
    """Keep raw model IDs/endpoints while selecting the correct native dialect.

    DSPy's openai provider emits max_completion_tokens; its ollama provider emits
    max_tokens. A server URL alone does not change that choice. The configured
    dialect is recorded in task settings and participates in native LM identity.
    """
    if not isinstance(settings, TaskLMSettings):
        raise TypeError("Task clients require TaskLMSettings with an explicit native provider")
    kwargs = settings.model_dump(exclude={"model", "provider", "base_url", "api_key", "api_key_env"})
    if kwargs["seed"] is None:
        kwargs.pop("seed")
    return dspy.LM(
        settings.provider + "/" + settings.model,
        model_type="chat",
        engine="lm15",
        api_base=settings.base_url,
        api_key=settings.api_key.get_secret_value() if settings.api_key else "cookbook-no-key",
        **kwargs,
    )
