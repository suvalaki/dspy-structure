"""Explicit recipe ensemble construction, shared context and native requests."""

import json

import dspy
import pytest
from pydantic import ValidationError

from dspy_structure.ensemble import (
    BalancedPermutations,
    EnsembleDecisionSampler,
    MeanLogProbability,
    MeanProbability,
    RandomPermutations,
)
from dspy_structure_cookbook_hotpotqa import run, study
from dspy_structure_cookbook_hotpotqa.portfolio import PROTOCOL, architecture_catalog
from dspy_structure_cookbook_hotpotqa.settings import EnsembleSettings, HotpotSettings


def test_explicit_ensemble_defaults_are_public_and_inspection_has_no_runtime_io(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Inspection cannot configure cache, clients or data")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dspy, "configure_cache", forbidden)
    result = study.main([])
    assert PROTOCOL == result["protocol"] == "hotpotqa_complete_architecture_v4"
    assert result["settings"]["ensemble"] == {
        "n": 8,
        "permutation": "random",
        "aggregation": "mean_probability",
        "permutation_seed": 7,
    }
    assert result["architecture_count"] == len(result["architectures"]) == 192
    assert result["settings"]["selection_size"] == result["settings"]["test_size"] == 4
    assert result["settings"]["trials"] == 3
    assert list(tmp_path.iterdir()) == []


def test_cli_parses_ensemble_configuration_without_authorizing_inference():
    result = study.main(
        [
            "--ensemble.n",
            "3",
            "--ensemble.permutation",
            "balanced",
            "--ensemble.aggregation",
            "mean_log_probability",
            "--ensemble.permutation-seed",
            "23",
        ]
    )
    assert result["settings"]["run"] is False
    assert result["settings"]["ensemble"] == {
        "n": 3,
        "permutation": "balanced",
        "aggregation": "mean_log_probability",
        "permutation_seed": 23,
    }


@pytest.mark.parametrize(
    "values",
    [
        {"n": 0},
        {"n": -1},
        {"n": True},
        {"n": 1.5},
        {"permutation_seed": -1},
        {"permutation_seed": 2**32},
        {"permutation_seed": True},
        {"permutation": "unknown"},
        {"aggregation": "unknown"},
        {"mode": "single"},
    ],
)
def test_invalid_ensemble_configuration_has_no_compatibility_modes(values):
    with pytest.raises(ValidationError):
        EnsembleSettings(**values)
    with pytest.raises(ValidationError):
        HotpotSettings(ensemble=values)


@pytest.mark.parametrize("permutation", ["random", "balanced"])
@pytest.mark.parametrize("aggregation", ["mean_probability", "mean_log_probability"])
def test_three_native_members_pool_once_for_one_logical_trial(
    hotpot_settings, native_providers, monkeypatch, permutation, aggregation
):
    constructed, draws, preparations = [], [], []
    configured = hotpot_settings(
        trials=1,
        ensemble={"n": 3, "permutation": permutation, "aggregation": aggregation, "permutation_seed": 23},
    )

    def probabilities(ids):
        # Strictly positive support makes either arithmetic or geometric
        # pooling well-defined while the first presented candidate is favored.
        return {key: 0.5 if key == ids[0] else 0.5 / (len(ids) - 1) for key in ids}

    native_providers.decision_probabilities = probabilities
    actual_middleware = run.middleware

    def middleware(portfolio, settings):
        def observe(call, context):
            preparations.append((context.trial_number, len(context.candidates)))
            return call

        return (*actual_middleware(portfolio, settings), observe)

    def sampler(**kwargs):
        result = EnsembleDecisionSampler(**kwargs)
        rng = result._weighted_rng

        class ObserveDraw:
            def choice(self, ids, *, p):
                draws.append((tuple(ids), list(p)))
                return rng.choice(ids, p=p)

        result._weighted_rng = ObserveDraw()
        constructed.append(result)
        return result

    monkeypatch.setattr(run, "middleware", middleware)
    monkeypatch.setattr(run, "EnsembleDecisionSampler", sampler)
    report = run.execute(
        configured,
        lm_factory=native_providers,
        decision_lm_factory=native_providers,
    )
    assert report.status == "completed" and report.protocol == "hotpotqa_complete_architecture_v4"
    assert report.settings["ensemble"] == configured.ensemble.model_dump(mode="json")
    assert len(report.runs) == 3 and all(len(item.attempts) == 1 for item in report.runs)
    assert all(item.attempts[0].score == item.heldout.answer_f1 == 100 for item in report.runs)
    assert len(constructed) == 1 and constructed[0].decision_calls == len(draws) == 1
    assert preparations == [(0, 192)]
    native = [payload for url, payload in native_providers.requests if url.endswith("/v1/systemone")]
    assert len(native) == 3
    domain = tuple(architecture_catalog())
    permutation_type = RandomPermutations if permutation == "random" else BalancedPermutations
    expected_orders = permutation_type(seed=23)(domain, 3)
    orders = [tuple(payload["questions"]["selection"]["criteria"]) for payload in native]
    assert orders == list(expected_orders)
    assert all(set(order) == set(domain) for order in orders)
    assert all(payload["state"]["inputs"]["evidence"]["history"] == [] for payload in native)
    assert all("qa-" not in json.dumps(payload) and "New York City" not in json.dumps(payload) for payload in native)
    pooling = MeanProbability() if aggregation == "mean_probability" else MeanLogProbability()
    expected = pooling([probabilities(order) for order in orders])
    recorded = constructed[0].decisions[0]["root"]
    assert recorded["probabilities"] == pytest.approx(expected)
    assert draws[0][0] == domain
    decision = next(item for item in report.runs if item.sampler == "decision")
    assert recorded["selected"] == decision.attempts[0].architecture
    assert len(native_providers.clients) == len(native_providers.closed) == 4
