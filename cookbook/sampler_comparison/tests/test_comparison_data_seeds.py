"""One loaded data pair is shared by samplers within each independent seed block."""

import json

import pytest
from comparison_test_support import NativeProviderFactory, rows, settings
from pydantic import ValidationError

from dspy_structure_cookbook_sampler_comparison import experiment, run
from dspy_structure_cookbook_sampler_comparison.callbacks import RunnerCallback
from dspy_structure_cookbook_sampler_comparison.settings import ComparisonSettings


def test_plan_records_base_offset_and_each_actual_split_seed_including_wraparound():
    configured = ComparisonSettings(data_seed=2**32 - 2, seeds=[1, 4, 9])
    plan = run.make_plan(configured)
    assert plan.schema_version == 5 and plan.data_seed == 2**32 - 2
    assert [(block.seed, block.data_seed) for block in plan.blocks] == [(1, 2**32 - 1), (4, 2), (9, 7)]
    assert configured.data_seed == 2**32 - 2
    assert run.Plan.model_validate_json(plan.model_dump_json()) == plan


def test_each_data_pair_is_loaded_once_and_shared_unchanged_across_all_three_samplers(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True, seeds=[3, 7], data_seed=100, trials=1, selection_size=1, test_size=1, output=tmp_path / "campaign"
    )
    loaded, observed, conditions = [], [], []
    native_run = experiment.run_one

    def load(*, selection_size, test_size, seed):
        pair = rows(f"selection-seed{seed}", selection_size), rows(f"heldout-seed{seed}", test_size)
        loaded.append((seed, pair))
        return *pair, {}

    def observe(options, policy, seed, order, selection, heldout, **kwargs):
        observed.append((seed, policy, selection, heldout))
        return native_run(options, policy, seed, order, selection, heldout, **kwargs)

    class ObserveConditions(RunnerCallback):
        def on_run_start(self, context):
            conditions.append((context.seed, dict(context.conditions)))

    monkeypatch.setattr(experiment, "run_one", observe)
    report = run.execute(
        configured,
        data_loader=load,
        lm_factory=factory,
        decision_lm_factory=factory,
        callbacks=(ObserveConditions(),),
    )
    assert [seed for seed, pair in loaded] == [103, 107]
    assert len(observed) == 6 and set(report.data) == {3, 7}
    for sampler_seed, (actual_seed, pair) in zip(configured.seeds, loaded, strict=True):
        block = [record for record in observed if record[0] == sampler_seed]
        assert {policy for seed, policy, selection, heldout in block} == {"random", "tpe", "decision"}
        assert all(selection is pair[0] and heldout is pair[1] for seed, policy, selection, heldout in block)
        identity = report.data[sampler_seed]
        assert identity.data_seed == actual_seed and identity.source == "injected"
        assert identity.selection_ids == (f"selection-seed{actual_seed}-0",)
        assert identity.heldout_ids == (f"heldout-seed{actual_seed}-0",)
        assert len(identity.selection_sha256) == len(identity.heldout_sha256) == 64
        assert all(
            item["data_seed"] == actual_seed
            and item["selection_sha256"] == identity.selection_sha256
            and item["heldout_sha256"] == identity.heldout_sha256
            for seed, item in conditions
            if seed == sampler_seed
        )
    assert report.data[3].selection_sha256 != report.data[7].selection_sha256
    assert all("HELDOUT-SEED" not in json.dumps(context) for context in factory.contexts)
    assert run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text()) == report


def test_later_block_load_failure_preserves_completed_block_lineage_without_reusing_it(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(
        run=True, seeds=[2, 5, 8], data_seed=20, trials=1, selection_size=1, test_size=1, output=tmp_path / "campaign"
    )
    seeds = []

    def load(*, selection_size, test_size, seed):
        seeds.append(seed)
        if seed == 25:
            raise ValueError("offline second block load failure")
        return rows(f"selection-seed{seed}"), rows(f"heldout-seed{seed}"), {}

    with pytest.raises(ValueError, match="second block"):
        run.execute(configured, data_loader=load, lm_factory=factory, decision_lm_factory=factory)
    report = run.CampaignReport.model_validate_json((configured.output / "campaign.json").read_text())
    assert seeds == [22, 25]
    assert report.status == "failed" and report.observed_runs == 3 and report.planned_runs == 9
    assert {item.seed for item in report.runs} == {2}
    assert set(report.data) == {2} and report.data[2].data_seed == 22
    assert len(factory.closed) == len(factory.clients)


def test_old_single_data_identity_and_schema_four_are_not_accepted(monkeypatch, tmp_path):
    factory = NativeProviderFactory(monkeypatch)
    configured = settings(run=True, seeds=[0], trials=1, selection_size=1, test_size=1, output=tmp_path / "campaign")
    report = run.execute(
        configured,
        data_loader=lambda **kwargs: (rows(), rows("heldout"), {}),
        lm_factory=factory,
        decision_lm_factory=factory,
    )
    value = report.model_dump(mode="json")
    with pytest.raises(ValidationError):
        run.CampaignReport.model_validate({**value, "schema_version": 4})
    with pytest.raises(ValidationError):
        run.CampaignReport.model_validate({**value, "data": next(iter(value["data"].values()))})
    plan = report.plan.model_dump(mode="json")
    with pytest.raises(ValidationError):
        run.Plan.model_validate({**plan, "schema_version": 4})
    with pytest.raises(ValidationError, match="actual data seed"):
        identity = next(iter(value["data"].values()))
        run.CampaignReport.model_validate({**value, "data": {0: {**identity, "data_seed": 123}}})
    with pytest.raises(ValidationError, match="planned sampler seed"):
        run.CampaignReport.model_validate({**value, "data": {999: identity}})
    with pytest.raises(ValidationError, match="requires its seed block"):
        run.CampaignReport.model_validate({**value, "data": {}})
    with pytest.raises(ValidationError, match="partition sizes"):
        run.CampaignReport.model_validate({**value, "data": {0: {**identity, "selection_ids": []}}})
    with pytest.raises(ValidationError, match="distinct sampler seeds"):
        run.Plan.model_validate({**plan, "blocks": [plan["blocks"][0], plan["blocks"][0]]})
    with pytest.raises(ValidationError, match="modulo"):
        run.Plan.model_validate({**plan, "blocks": [{**plan["blocks"][0], "data_seed": 123}]})


@pytest.mark.parametrize("defect", ["duplicate_selection", "duplicate_heldout", "overlap", "negative_seed"])
def test_data_lineage_rejects_reused_ids_and_invalid_actual_seed(defect):
    value = {
        "source": "injected",
        "data_seed": 7,
        "selection_sha256": "0" * 64,
        "heldout_sha256": "1" * 64,
        "selection_ids": ("selection-a", "selection-b"),
        "heldout_ids": ("heldout-a", "heldout-b"),
    }
    if defect == "duplicate_selection":
        value["selection_ids"] = ("selection-a", "selection-a")
    elif defect == "duplicate_heldout":
        value["heldout_ids"] = ("heldout-a", "heldout-a")
    elif defect == "overlap":
        value["heldout_ids"] = ("selection-a", "heldout-b")
    else:
        value["data_seed"] = -1
    with pytest.raises(ValidationError):
        run.DataIdentity.model_validate(value)
