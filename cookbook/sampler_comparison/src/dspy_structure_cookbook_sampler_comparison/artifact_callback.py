"""Explicit recorded-study plots, with optional native MLflow artifact upload."""

from typing import TYPE_CHECKING

from dspy_structure_cookbook_sampler_comparison.callbacks import CampaignContext, RunnerCallback

if TYPE_CHECKING:
    from dspy_structure_cookbook_sampler_comparison.run import CampaignReport


class StudyArtifactsCallback(RunnerCallback):
    """Enable local plots and upload only files this invocation generated.

    Importing or constructing this callback initializes neither Matplotlib nor
    tracking. It performs no evaluation. Omit it from execute(callbacks=...) to
    keep native reports without generating or uploading study plots.
    """

    def on_campaign_end(self, context: CampaignContext, result: "CampaignReport") -> None:
        from dspy_structure_cookbook_sampler_comparison.plots import write_study_plots

        paths = write_study_plots(result, context.output / "plots")
        if context.study_run_id is not None:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=context.tracking_uri)
            for path in paths:
                client.log_artifact(context.study_run_id, str(path), artifact_path="plots")
