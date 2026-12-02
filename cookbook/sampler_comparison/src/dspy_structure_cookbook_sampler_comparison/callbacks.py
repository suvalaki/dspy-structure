"""Small observational hooks for the existing native optimization runner."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import optuna

from dspy_structure_cookbook.reporting import JSONValue
from dspy_structure_cookbook_sampler_comparison.reporting import HeldoutReport, RunReport, TrialTrace

if TYPE_CHECKING:
    from dspy_structure_cookbook_sampler_comparison.run import CampaignReport


@dataclass(frozen=True)
class CampaignContext:
    """Detached safe conditions and optional native study artifact destination."""

    output: Path
    conditions: Mapping[str, JSONValue]
    study_run_id: str | None = None
    tracking_uri: str | None = None


@dataclass(frozen=True)
class RunContext:
    """Identify one sampler/seed run, without providers or credential settings.

    Conditions and result payloads are detached snapshots. Native trial/study
    arguments retain their normal Optuna behavior; callbacks are trusted code.
    """

    policy: str
    seed: int
    order: int
    conditions: Mapping[str, JSONValue]


class RunnerCallback:
    """Override the lifecycle stages needed by a logging backend.

    Starts precede the relevant application work. Trial ends follow native
    storage completion and include failed/pruned trials. Assessment is separate
    from search. End hooks unwind in reverse registration order, so outer logging
    scopes remain active for additional callbacks. Callback errors stop the run;
    all run-end hooks still get a cleanup opportunity. No scheduling is added.
    """

    def on_run_start(self, context: RunContext) -> None:
        """Begin one optimization run before constructing its clients/study."""

    def on_trial_start(self, context: RunContext, trial: optuna.Trial) -> None:
        """Begin a native trial before selecting or evaluating its program."""

    def on_trial_end(
        self, context: RunContext, study: optuna.Study, trial: optuna.trial.FrozenTrial, result: TrialTrace
    ) -> None:
        """Observe one completed, failed or pruned native trial and its result."""

    def on_assessment_start(self, context: RunContext, best_params: Mapping[str, str], best_score: float) -> None:
        """Begin heldout assessment of the actual selected winner."""

    def on_assessment_end(self, context: RunContext, result: HeldoutReport) -> None:
        """Observe heldout results, including a failed assessment."""

    def on_run_end(self, context: RunContext, result: RunReport) -> None:
        """Observe the final report and release callback-owned logging scopes."""

    def on_campaign_end(self, context: CampaignContext, result: "CampaignReport") -> None:
        """Observe one terminal campaign, unwinding in reverse callback order.

        Each hook receives detached conditions/results. All terminal hooks get
        one opportunity, even when another fails; an existing application error
        remains primary. There are no default plot callbacks in execute().
        """
