"""Recorded plotting data, real image encoders and isolated figure lifecycle."""

import csv
from pathlib import Path

import matplotlib
import pytest
from matplotlib._pylab_helpers import Gcf
from matplotlib.figure import Figure
from PIL import Image

from dspy_structure_cookbook_sampler_comparison.plots import write_study_plots
from dspy_structure_cookbook_sampler_comparison.reporting import RunReport, TrialTrace
from dspy_structure_cookbook_sampler_comparison.run import Block, CampaignReport, DataIdentity, make_plan
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings


def recorded_run(policy, seed, scores, *, limit=8, order=0, states=None):
    trials = []
    incumbent = None
    completed = 0
    for number, score in enumerate(scores):
        if score is not None:
            completed += 1
            incumbent = max(incumbent, score) if incumbent is not None else score
        trials.append(
            TrialTrace(
                policy=policy,
                seed=seed,
                order=order,
                number=number,
                state="COMPLETE" if score is not None else states[number] if states else "FAIL",
                params={"root": f"architecture-{number}"},
                score=score,
                incumbent=incumbent,
                cumulative_completed_evaluations=completed,
            )
        )
    best = max((trial for trial in trials if trial.score is not None), key=lambda trial: trial.score, default=None)
    return RunReport(
        policy=policy,
        seed=seed,
        order=order,
        target_percent=None,
        trial_limit=limit,
        termination="attempt_limit" if len(trials) == limit else "provider_error",
        attempts=len(trials),
        completed_evaluations=completed,
        best_params=best.params if best is not None else None,
        best_score=best.score if best is not None else None,
        trials=trials,
    )


def campaign(runs, *, seeds=(2, 7, 11, 13), status="failed"):
    plan = make_plan(ComparisonSettings(seeds=list(seeds), trials=8, selection_size=17))
    return CampaignReport(
        status=status,
        plan=plan,
        planned_runs=len(seeds) * 3,
        observed_runs=len(runs),
        runs=runs,
        data={
            block.seed: DataIdentity(
                source="injected",
                data_seed=block.data_seed,
                selection_sha256="0" * 64,
                heldout_sha256="1" * 64,
                selection_ids=tuple(f"selection-{block.seed}-{index}" for index in range(plan.selection_size)),
                heldout_ids=tuple(f"heldout-{block.seed}-{index}" for index in range(plan.test_size)),
            )
            for block in plan.blocks
            if any(run.seed == block.seed for run in runs)
        },
    )


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_partial_failed_pruned_and_missing_seed_curves_use_actual_attempts_and_support(tmp_path):
    report = campaign(
        [
            recorded_run("random", 2, [None, 40, None, 55], states=["FAIL", "COMPLETE", "PRUNED", "COMPLETE"]),
            recorded_run("random", 7, [None, 60], limit=2),
            recorded_run("tpe", 2, [None, None], states=["PRUNED", "FAIL"], order=1),
            recorded_run("decision", 11, [], order=2),
        ]
    )
    original = report.model_dump_json()
    paths = write_study_plots(report, tmp_path / "plots")
    assert report.model_dump_json() == original
    assert {path.name for path in paths} == {
        "aggregate_best_score.png",
        "aggregate_best_score.svg",
        "seed_panels.png",
        "seed_panels.svg",
        "curves.csv",
        "aggregate_curves.csv",
    }
    curves = read_rows(tmp_path / "plots" / "curves.csv")
    random_two = [row for row in curves if row["sampler"] == "random" and row["seed"] == "2"]
    assert [row["attempt"] for row in random_two] == ["1", "2", "3", "4"]
    assert [row["incumbent_percent"] for row in random_two] == ["", "40.0", "40.0", "55.0"]
    assert [row["state"] for row in random_two] == ["FAIL", "COMPLETE", "PRUNED", "COMPLETE"]
    assert [row["score_percent"] for row in random_two] == ["", "40.0", "", "55.0"]
    assert len(curves) == 8 and all(int(row["attempt"]) <= 4 for row in curves)
    aggregate = read_rows(tmp_path / "plots" / "aggregate_curves.csv")
    random = [row for row in aggregate if row["sampler"] == "random"]
    assert [(row["attempt"], row["available_seeds"], row["scored_seeds"]) for row in random] == [
        ("1", "2", "0"),
        ("2", "2", "2"),
        ("3", "1", "1"),
        ("4", "1", "1"),
    ]
    assert all(row["planned_seeds"] == "4" for row in aggregate)
    assert random[0]["mean_incumbent_percent"] == random[0]["minimum_incumbent_percent"] == ""
    assert random[1]["mean_incumbent_percent"] == "50.0"
    assert random[1]["minimum_incumbent_percent"] == "40.0" and random[1]["maximum_incumbent_percent"] == "60.0"
    assert random[2]["mean_incumbent_percent"] == "40.0"  # Seed 7 is not carried beyond its recorded stop.
    assert all(row["mean_incumbent_percent"] == "" for row in aggregate if row["sampler"] == "tpe")
    assert not any(row["sampler"] == "decision" for row in aggregate)
    for path in paths[:4]:
        assert path.stat().st_size > 1000
    with Image.open(tmp_path / "plots" / "aggregate_best_score.png") as image:
        assert image.format == "PNG" and image.width == 1800 and image.height == 1050
    panels = (tmp_path / "plots" / "seed_panels.svg").read_text(encoding="utf-8")
    assert all(f"Seed {seed}" in panels for seed in (2, 7, 11, 13))
    assert "No trial attempts recorded" in panels
    aggregate_svg = (tmp_path / "plots" / "aggregate_best_score.svg").read_text(encoding="utf-8")
    assert "minimum to maximum, not a confidence interval" in aggregate_svg


@pytest.mark.parametrize("runs", [[], [recorded_run("random", 2, [None], limit=1)]])
def test_unscored_campaign_renders_an_explicit_blank_plot_and_header_only_or_null_csv(tmp_path, runs):
    write_study_plots(campaign(runs, seeds=(2,)), tmp_path)
    svg = (tmp_path / "aggregate_best_score.svg").read_text(encoding="utf-8")
    assert "No scored trial attempts recorded" in svg
    rows = read_rows(tmp_path / "aggregate_curves.csv")
    assert len(rows) == len(runs)
    assert all(row["mean_incumbent_percent"] == "" and row["scored_seeds"] == "0" for row in rows)
    assert (tmp_path / "curves.csv").read_text(encoding="utf-8").startswith("sampler,seed,order,attempt,state,")


def test_renderer_uses_exact_recorded_incumbent_and_dynamic_policy_and_budget(tmp_path):
    observed = recorded_run("custom", 91, [100], limit=1)
    observed.trials[0].incumbent = 99.0
    report = campaign([observed], seeds=(91,))
    report.plan = report.plan.model_copy(update={"blocks": (Block(seed=91, data_seed=98, policies=("custom",)),)})
    report.planned_runs = 1
    report.status = "complete"
    write_study_plots(report, tmp_path)
    assert read_rows(tmp_path / "curves.csv")[0]["incumbent_percent"] == "99.0"
    aggregate = read_rows(tmp_path / "aggregate_curves.csv")
    assert len(aggregate) == 1 and aggregate[0]["mean_incumbent_percent"] == "99.0"
    svg = (tmp_path / "seed_panels.svg").read_text(encoding="utf-8")
    assert "Seed 91" in svg and "custom" in svg and "1/1 runs recorded" in svg
    with Image.open(tmp_path / "seed_panels.png") as image:
        assert image.width == 1800  # Keep full title/footer readable with just one seed.


def test_real_rendering_preserves_global_matplotlib_state_and_clears_unregistered_figures(tmp_path, monkeypatch):
    before = dict(matplotlib.rcParams)
    registered = Gcf.get_all_fig_managers()
    cleared = []
    original_clear = Figure.clear

    def clear(figure, *args, **kwargs):
        cleared.append(figure)
        return original_clear(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "clear", clear)
    write_study_plots(campaign([recorded_run("tpe", 2, [0, 0], limit=2)]), tmp_path)
    assert Gcf.get_all_fig_managers() == registered and dict(matplotlib.rcParams) == before
    assert len({id(figure) for figure in cleared}) == 2
    assert all(figure.axes == [] for figure in cleared)


def test_failed_encoder_still_clears_the_figure_without_changing_global_state(tmp_path, monkeypatch):
    figures = []

    def fail(figure, path, **kwargs):
        figures.append(figure)
        raise OSError("offline full disk")

    monkeypatch.setattr(Figure, "savefig", fail)
    with pytest.raises(OSError, match="offline full disk"):
        write_study_plots(campaign([]), tmp_path)
    assert len(figures) == 1 and figures[0].axes == []
    assert {path.name for path in Path(tmp_path).iterdir()} == {"curves.csv", "aggregate_curves.csv"}


def test_duplicate_sampler_seed_runs_are_rejected_before_inflating_aggregate_support(tmp_path):
    report = campaign([recorded_run("random", 2, [40]), recorded_run("random", 2, [60], order=1)], seeds=(2,))
    with pytest.raises(ValueError, match="single optimization run per sampler and seed"):
        write_study_plots(report, tmp_path / "plots")
    assert not (tmp_path / "plots").exists()
