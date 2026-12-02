"""Render recorded study results without evaluation, tracking or global pyplot state."""

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, TypedDict

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

if TYPE_CHECKING:
    from dspy_structure_cookbook_sampler_comparison.run import CampaignReport


class _CurveRow(TypedDict):
    sampler: str
    seed: int
    order: int
    attempt: int
    state: str
    score_percent: float | None
    incumbent_percent: float | None
    trial_limit: int


class _AggregateRow(TypedDict):
    sampler: str
    attempt: int
    planned_seeds: int
    available_seeds: int
    scored_seeds: int
    mean_incumbent_percent: float | None
    minimum_incumbent_percent: float | None
    maximum_incumbent_percent: float | None


_CURVE_FIELDS = tuple(_CurveRow.__annotations__)
_AGGREGATE_FIELDS = tuple(_AggregateRow.__annotations__)
_COLORS = ("#64748B", "#2563EB", "#D97706", "#059669", "#9333EA", "#DB2777")
_KNOWN_COLORS = dict(zip(("random", "tpe", "decision"), _COLORS, strict=False))
_LABELS = {"random": "Random", "tpe": "TPE", "decision": "Decision"}


def _recorded_rows(report: "CampaignReport") -> list[_CurveRow]:
    """Keep every actual attempt, including unscored failures and pruning."""
    return [
        _CurveRow(
            sampler=run.policy,
            seed=run.seed,
            order=run.order,
            attempt=trial.number + 1,
            state=trial.state,
            score_percent=trial.score,
            incumbent_percent=trial.incumbent,
            trial_limit=run.trial_limit,
        )
        for run in sorted(report.runs, key=lambda item: (item.seed, item.order, item.policy))
        for trial in run.trials
    ]


def _aggregate_rows(report: "CampaignReport", rows: Sequence[_CurveRow]) -> list[_AggregateRow]:
    grouped: dict[tuple[str, int], list[_CurveRow]] = defaultdict(list)
    for row in rows:
        grouped[row["sampler"], row["attempt"]].append(row)
    planned = {
        policy: len({block.seed for block in report.plan.blocks if policy in block.policies}) for policy, _ in grouped
    }
    result = []
    for (policy, attempt), records in sorted(grouped.items()):
        values = [row["incumbent_percent"] for row in records if row["incumbent_percent"] is not None]
        result.append(
            _AggregateRow(
                sampler=policy,
                attempt=attempt,
                planned_seeds=planned[policy],
                available_seeds=len({row["seed"] for row in records}),
                scored_seeds=len(values),
                mean_incumbent_percent=mean(values) if values else None,
                minimum_incumbent_percent=min(values) if values else None,
                maximum_incumbent_percent=max(values) if values else None,
            )
        )
    return result


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _style_axis(axis: Axes, *, budget: int, limits: tuple[float, float]) -> None:
    axis.set_xlim(0.6, max(1, budget) + 0.4)
    axis.set_ylim(*limits)
    interval = max(1, math.ceil(budget / 7))
    axis.set_xticks(sorted({1, budget, *range(interval, budget + 1, interval)}))
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#CBD5E1")
    axis.tick_params(colors="#64748B", labelsize=9)
    axis.set_xlabel("Attempted trial (one-based)", color="#334155")
    axis.set_ylabel("Best selection accuracy so far (%)", color="#334155")


def _limits(rows: Sequence[_CurveRow]) -> tuple[float, float]:
    values = [row["incumbent_percent"] for row in rows if row["incumbent_percent"] is not None]
    if not values:
        return 0, 100
    margin = max(2, (max(values) - min(values)) * 0.12)
    return max(0, min(values) - margin), min(100, max(values) + margin)


def _annotation(axis: Axes, text: str) -> None:
    axis.text(0.5, 0.5, text, transform=axis.transAxes, ha="center", va="center", color="#64748B")


def _save(figure: Figure, output: Path, name: str) -> tuple[Path, Path]:
    """An unregistered Agg figure is cleared even when an encoder/write fails."""
    paths = output / f"{name}.png", output / f"{name}.svg"
    try:
        FigureCanvasAgg(figure)
        for path in paths:
            figure.savefig(path, dpi=150, facecolor="white")
    finally:
        figure.clear()
    return paths


def write_study_plots(report: "CampaignReport", output: Path) -> tuple[Path, ...]:
    """Save recorded per-seed steps, mean/min-max steps and their explicit support.

    The destination is owned by the caller. Null incumbents before a first score
    remain blank CSV cells and gaps. Aggregates include only seeds with an actual
    record at that attempt, and average only their non-null recorded incumbents.
    Early-stopped, missing and partial runs are never extended to their budget.
    Shading is the observed seed range, not a confidence interval.

    Args:
        report: Current complete or failed campaign snapshot, without rescoring.
        output: Directory for four rendered images and two recorded-curve CSVs.

    Returns:
        The six local artifact paths, suitable for native artifact logging.

    Raises:
        ValueError: More than one run would count the same sampler/seed twice.
    """
    identities = [(run.policy, run.seed) for run in report.runs]
    if len(identities) != len(set(identities)):
        raise ValueError("Study plots require a single optimization run per sampler and seed")
    output.mkdir(parents=True, exist_ok=True)
    rows = _recorded_rows(report)
    aggregate = _aggregate_rows(report, rows)
    csv_paths = output / "curves.csv", output / "aggregate_curves.csv"
    _write_csv(csv_paths[0], _CURVE_FIELDS, rows)
    _write_csv(csv_paths[1], _AGGREGATE_FIELDS, aggregate)
    seeds = sorted({block.seed for block in report.plan.blocks} | {run.seed for run in report.runs})
    policies = sorted({policy for block in report.plan.blocks for policy in block.policies})
    colors = {policy: _KNOWN_COLORS.get(policy, _COLORS[index % len(_COLORS)]) for index, policy in enumerate(policies)}
    handles = [Line2D([0], [0], color=colors[policy], lw=2.3, label=_LABELS.get(policy, policy)) for policy in policies]
    budget = max((run.trial_limit for run in report.runs), default=report.plan.trials)
    limits = _limits(rows)
    subtitle = (
        f"{len(seeds)} planned seeds · {report.plan.selection_size} selection articles · "
        f"{report.observed_runs}/{report.planned_runs} runs recorded · {report.status}"
    )

    figure = Figure(figsize=(12, 7), facecolor="white")
    axis = figure.subplots()
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.25, top=0.75)
    figure.text(0.09, 0.94, "Sampler comparison | Best score by attempted trial", fontsize=20, weight="bold")
    figure.text(0.09, 0.89, subtitle, fontsize=11, color="#475569")
    _style_axis(axis, budget=budget, limits=limits)
    for policy in policies:
        points = [row for row in aggregate if row["sampler"] == policy]
        x = [row["attempt"] for row in points]
        y = [row["mean_incumbent_percent"] if row["mean_incumbent_percent"] is not None else math.nan for row in points]
        low = [
            row["minimum_incumbent_percent"] if row["minimum_incumbent_percent"] is not None else math.nan
            for row in points
        ]
        high = [
            row["maximum_incumbent_percent"] if row["maximum_incumbent_percent"] is not None else math.nan
            for row in points
        ]
        axis.fill_between(x, low, high, step="post", color=colors[policy], alpha=0.12, linewidth=0)
        axis.step(x, y, where="post", color=colors[policy], lw=2.3, marker=".", markersize=3)
    if not any(row["incumbent_percent"] is not None for row in rows):
        _annotation(axis, "No scored trial attempts recorded")
    figure.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.85), ncol=max(1, len(policies)), frameon=False
    )
    figure.text(
        0.09,
        0.14,
        "Mean recorded incumbent; shading is the seed minimum to maximum, not a confidence interval.",
        fontsize=10,
        color="#475569",
    )
    figure.text(
        0.09,
        0.09,
        "Only actual records contribute at each attempt; available/scored seed counts are in aggregate_curves.csv.",
        fontsize=9.5,
        color="#64748B",
    )
    aggregate_paths = _save(figure, output, "aggregate_best_score")

    columns = min(3, max(1, len(seeds)))
    panel_rows = max(1, math.ceil(len(seeds) / columns))
    figure = Figure(figsize=(max(12, 5 * columns), 3.4 * panel_rows + 2.2), facecolor="white")
    axes = figure.subplots(panel_rows, columns, squeeze=False)
    figure.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.75, hspace=0.55, wspace=0.3)
    figure.text(0.09, 0.95, "Sampler comparison | Individual seeds", fontsize=20, weight="bold")
    figure.text(0.09, 0.9, subtitle, fontsize=11, color="#475569")
    figure.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.86), ncol=max(1, len(policies)), frameon=False
    )
    for index, axis in enumerate(axes.flat):
        if index >= len(seeds):
            axis.set_visible(False)
            continue
        seed = seeds[index]
        _style_axis(axis, budget=budget, limits=limits)
        axis.set_title(f"Seed {seed}", loc="left", weight="bold", fontsize=12)
        points = [row for row in rows if row["seed"] == seed]
        for policy in policies:
            series = [row for row in points if row["sampler"] == policy]
            axis.step(
                [row["attempt"] for row in series],
                [row["incumbent_percent"] if row["incumbent_percent"] is not None else math.nan for row in series],
                where="post",
                color=colors[policy],
                lw=2,
                marker=".",
                markersize=3,
            )
        if not points:
            _annotation(axis, "No trial attempts recorded")
        elif not any(row["incumbent_percent"] is not None for row in points):
            _annotation(axis, "No scored trial attempts recorded")
    figure.text(
        0.09,
        0.075,
        "Recorded incumbents only. Failed/pruned attempts consume trials; missing and early-stopped attempts are not imputed.",
        fontsize=9.5,
        color="#64748B",
    )
    seed_paths = _save(figure, output, "seed_panels")
    return *aggregate_paths, *seed_paths, *csv_paths
