"""Explicit CLI runner setup for data, native caching and optional MLflow tracing."""

import json
import os

import dspy
from dspy.utils.exceptions import AdapterParseError
from pydantic_settings import CliApp

from dspy_structure_cookbook_hotpotqa.callbacks import MLflowCallback, StudyArtifactsCallback
from dspy_structure_cookbook_hotpotqa.error_policy import ScoreFailure
from dspy_structure_cookbook_hotpotqa.first_task_trace import FirstTaskTrace
from dspy_structure_cookbook_hotpotqa.objective_reporting import ConditionalObjective
from dspy_structure_cookbook_hotpotqa.reporting import StudyReport
from dspy_structure_cookbook_hotpotqa.run import execute
from dspy_structure_cookbook_hotpotqa.settings import HotpotSettings


def main(cli_args=None):
    """Inspect by default; only an explicit --run configures caches/models/logging."""
    settings = CliApp.run(HotpotSettings, cli_args=cli_args)
    error_policy = ScoreFailure(exceptions=(AdapterParseError,), score=0.0)
    if not settings.run:
        result = execute(settings, error_policy=error_policy)
        print(json.dumps(result, indent=2))
        return result
    # Ordinary application-owned DSPy cache setup, deliberately visible here.
    # Child predictors reuse a call only when native serialized inputs and
    # generation settings match. This does not memoize whole module execution.
    dspy.configure_cache(enable_memory_cache=True, enable_disk_cache=True, disk_cache_dir=str(settings.cache_dir))
    callbacks = []
    if settings.mlflow_uri is not None:
        import mlflow

        os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
        # Keep task evaluation tracing off; retain native decision call traces.
        mlflow.dspy.autolog(
            log_traces=settings.decision_traces, log_traces_from_eval=False, log_compiles=False, log_evals=False
        )
        callbacks.append(
            MLflowCallback(settings.mlflow_uri, settings.experiment_name, objective=ConditionalObjective(scale=100.0))
        )
        if settings.decision_traces:
            # One complete task audit per trial/heldout, not every article.
            # Keep log_traces_from_eval=False: the callback runs the first
            # example once, and native Evaluate scores its existing prediction.
            callbacks.append(FirstTaskTrace())
    # Artifact generation is explicitly enabled at experiment construction.
    callbacks.append(StudyArtifactsCallback())
    result = execute(
        settings, callbacks=tuple(callbacks), error_policy=ScoreFailure(exceptions=(AdapterParseError,), score=0.0)
    )
    assert isinstance(result, StudyReport)
    print(result.model_dump_json(indent=2))
    return result


if __name__ == "__main__":
    main()
