"""Run a cookbook study with visible native cache and trace setup.

Inspect by omitting --run. Settings come from the explicitly selected JSON file;
the cache directory belongs to this application, not to dspy-structure.
"""

import json
import os
from pathlib import Path
from typing import Any

import dspy
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from dspy_structure_cookbook_ag_news.data import load_splits
from dspy_structure_cookbook_sampler_comparison.artifact_callback import StudyArtifactsCallback
from dspy_structure_cookbook_sampler_comparison.run import execute
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings


class StudyScriptSettings(BaseSettings):
    """Explicit script inputs; no ambient environment or dotenv configuration."""

    model_config = SettingsConfigDict(extra="forbid", cli_kebab_case=True, cli_implicit_flags=True)

    settings_file: Path
    cache_dir: Path
    data_file: Path | None = None
    run: bool = False

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        """Only constructor and native CLI values may authorize this script."""
        return (init_settings,)


def main(cli_args=None, *, data_loader=load_splits):
    """Inspect or run typed settings with application-owned cache configuration."""
    options = CliApp.run(StudyScriptSettings, cli_args=cli_args)
    values: dict[str, Any] = json.loads(options.settings_file.read_text(encoding="utf-8"))
    # Execution requires the script's explicit --run, even if JSON says run=true.
    values["run"] = options.run
    settings = ComparisonSettings(**values)
    if settings.run and not settings.list:
        if options.data_file is not None:
            if data_loader is not load_splits:
                raise ValueError("Choose --data-file or a supplied data_loader, not both")
            from dspy_structure_cookbook_sampler_comparison.seeded_data import cached_pool_loader

            data_loader = cached_pool_loader(options.data_file)
        if settings.mlflow.enabled and settings.mlflow.log_traces:
            # Native DSPy autologging attaches scores immediately after each
            # article trace ends. Export synchronously so even fast cache hits
            # have a persisted trace before MLflow attaches that assessment.
            # Set this at application startup, before the first MLflow trace;
            # changing the environment cannot reconfigure an existing exporter.
            os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
        # This is ordinary DSPy application setup. Keep it here, before the
        # complete campaign, so every sampler/seed shares this native namespace.
        # Per-model task.cache and decision.cache remain explicit JSON settings.
        dspy.configure_cache(
            enable_memory_cache=True,
            enable_disk_cache=True,
            disk_cache_dir=str(options.cache_dir),
        )
    return execute(settings, data_loader=data_loader, callbacks=(StudyArtifactsCallback(),))


if __name__ == "__main__":
    main()
