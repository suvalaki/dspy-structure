"""Generate cookbook comparison tables from complete recorded experiments only."""

import csv
import io
import json
from pathlib import Path

from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from dspy_structure_cookbook.catalog import TASK_NAMES
from dspy_structure_cookbook.run import write_text_atomic


def summarize(source: Path, destination: Path) -> list[dict[str, str | int]]:
    """Validate all five task reports and write native-measurement CSV tables.

    Args:
        source: Root containing task/sampler-seedN.json records.
        destination: Directory for comparison.csv and strategies.csv.

    Returns:
        One comparison row for every complete task/policy report.
    """
    reports = []
    for name in TASK_NAMES:
        paths = sorted((source / name).glob("*-seed*.json"))
        if not paths:
            raise ValueError(f"Missing measured results for {name}")
        for path in paths:
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["status"] != "complete":
                raise ValueError(f"Incomplete experiment: {path}")
            if report["selection_metric_calls"] > report["metric_call_limit"]:
                raise ValueError(f"Selection budget exceeded: {path}")
            if not report["replay_verified"]:
                raise ValueError(f"Replay topology did not match: {path}")
            if set(report["heldout_references"]) != {"direct", "decomposed", "reviewed"}:
                raise ValueError(f"Missing reference evaluation: {path}")
            reports.append(report)
    comparisons: list[dict[str, str | int]] = []
    strategies: list[dict[str, str | int]] = []
    for report in reports:
        selected = report["heldout_selected"]
        direct = report["heldout_references"]["direct"]
        comparisons.append(
            {
                "Task": report["recipe"],
                "Sampler": report["conditions"]["sampler"],
                "Seed": report["conditions"]["seed"],
                "Selection N": report["conditions"]["selection_size"],
                "Held-out N": report["conditions"]["heldout_size"],
                "Direct %": f"{direct['quality_percent']:.2f}",
                "Selected %": f"{selected['quality_percent']:.2f}",
                "Delta points": f"{report['heldout_delta_vs_direct']:+.2f}",
                "Selected root": report["best_params"]["root"],
                "Calls/example": f"{selected['mean_logical_lm_calls']:.2f}",
                "Failures": selected["prediction_failures"],
            }
        )
        for name, measured in {**report["heldout_references"], "selected": selected}.items():
            strategies.append(
                {
                    "Task": report["recipe"],
                    "Sampler": report["conditions"]["sampler"],
                    "Strategy": name,
                    "Quality %": f"{measured['quality_percent']:.2f}",
                    "Calls/example": f"{measured['mean_logical_lm_calls']:.2f}",
                    "Failures": measured["prediction_failures"],
                    "Usage-bearing calls": measured["successful_calls_with_usage"],
                    "Cached or unreported": measured["cache_or_unreported_usage_calls"],
                    "Elapsed seconds": f"{measured['elapsed_seconds']:.3f}",
                }
            )
    destination.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("comparison.csv", comparisons), ("strategies.csv", strategies)):
        with io.StringIO(newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            write_text_atomic(handle.getvalue(), destination / filename)
    return comparisons


class Settings(BaseSettings):
    """Summarize explicitly selected saved reports; no ambient configuration is loaded."""

    model_config = SettingsConfigDict(cli_kebab_case=True, extra="forbid")

    source: Path = Path("evidence/cookbook")
    output: Path = Path("evidence/cookbook-summary")

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings
    ):
        return (init_settings,)

    def cli_cmd(self):
        """Validate all reports before emitting a comparison table."""
        print(json.dumps(summarize(self.source, self.output), indent=2))


def main():
    """Run Pydantic's native CLI parser with validated settings."""
    CliApp.run(Settings)


if __name__ == "__main__":
    main()
