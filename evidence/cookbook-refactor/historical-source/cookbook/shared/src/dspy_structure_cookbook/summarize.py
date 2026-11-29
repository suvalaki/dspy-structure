"""Generate cookbook comparison tables from complete recorded experiments only."""

import argparse
import csv
import json
from pathlib import Path

from dspy_structure_cookbook.data import TASKS


def summarize(source: Path, destination: Path) -> list[dict]:
    """Validate all five task reports and write native-measurement CSV tables.

    Args:
        source: Root containing task/sampler-seedN.json records.
        destination: Directory for comparison.csv and strategies.csv.

    Returns:
        One comparison row for every complete task/policy report.
    """
    reports = []
    for name in TASKS:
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
    comparisons, strategies = [], []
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
        with (destination / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evidence/cookbook"))
    parser.add_argument("--output", type=Path, default=Path("evidence/cookbook"))
    args = parser.parse_args()
    print(json.dumps(summarize(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
