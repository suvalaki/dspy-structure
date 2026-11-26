"""Executable example and benchmark regression checks, always offline."""

import csv
import json

import optuna
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportRequest

from benchmarks.run import POLICIES, exhaustive_reference, make_sampler, run_benchmark, write_results
from dspy_structure.choice import ModuleChoice
from dspy_structure.resolver import resolve
from examples.conditional import PairProgram, dataset, make_registry, metric, run_example
from examples.offline_provider import offline_decision_lm


@pytest.mark.parametrize("mode", ["random", "tpe", "semantic-mock"])
def test_runnable_example_offline(mode):
    result = run_example(mode, budget=2, seed=0)
    assert result["sampler"] == mode
    assert result["metric_calls"] == 10
    assert result["best_score"] > 0
    assert result["shared_strategy_separate_instances"]
    assert (
        result["mock_decision_http_calls"] > 0 if mode == "semantic-mock" else result["mock_decision_http_calls"] == 0
    )


def test_conditional_example_has_independent_nested_choices_and_shared_strategy():
    student = PairProgram()
    params = {
        "shared::strategy": "staged",
        "root.a:first::staged.a:adjuster": "zero",
        "root.a:second::staged.a:adjuster": "plus_one",
    }
    resolved = resolve(student, make_registry().snapshot(), optuna.trial.FixedTrial(params)).program
    assert resolved.first is not resolved.second
    assert resolved.first.adjuster is not resolved.second.adjuster
    assert resolved(x=10).y == 41
    assert all(metric(example, resolved(**example.inputs())) == 1 for example in dataset())
    assert isinstance(student.first, ModuleChoice)


def test_exhaustive_reference_and_measured_benchmark(tmp_path):
    reference = exhaustive_reference()
    assert len(reference) == 11
    assert max(row["score"] for row in reference) == 100
    assert sum(row["score"] == 100 for row in reference) == 2
    result = run_benchmark(seeds=[0], budget=2)
    assert len(result["runs"]) == len(POLICIES)
    assert len(result["trials"]) == len(POLICIES) * 2
    assert "mocked uniform" in result["conditions"]["semantic_evidence"]
    for run in result["runs"]:
        assert run["trials"] == 2
        assert run["metric_calls"] == run["metric_call_limit"] == 10
        assert 1 <= run["unique_architectures"] <= 2
        assert run["elapsed_seconds"] > 0
        assert run["mock_http_requests"] == run["decision_calls"]
    mock_sequences = []
    for policy in POLICIES:
        rows = [row for row in result["trials"] if row["policy"] == policy]
        assert [row["metric_calls"] for row in rows] == [5, 10]
        assert rows[1]["best_score"] >= rows[0]["best_score"]
        if policy.startswith("semantic_mock"):
            mock_sequences.append([row["params"] for row in rows])
    assert all(sequence == mock_sequences[0] for sequence in mock_sequences)
    output = tmp_path / "nested" / "results.json"
    write_results(result, output)
    assert json.loads(output.read_text(encoding="utf-8"))["runs"] == result["runs"]
    with output.with_suffix(".csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(result["trials"])
    assert json.loads(csv_rows[0]["params"]) == result["trials"][0]["params"]


def test_offline_provider_restores_transport_on_success_and_exception():
    original = StdlibTransport.stream
    with pytest.raises(RuntimeError, match="intentional"):
        with offline_decision_lm():
            assert StdlibTransport.stream is not original
            raise RuntimeError("intentional failure")
    assert StdlibTransport.stream is original
    with offline_decision_lm():
        transport = StdlibTransport()
        try:
            with pytest.raises(RuntimeError, match="refuses"):
                transport.stream(TransportRequest(method="GET", url="https://example.invalid/no-network"))
        finally:
            transport.close()
    assert StdlibTransport.stream is original


def test_live_mode_requires_explicit_permission_and_bad_args_fail():
    with pytest.raises(ValueError, match="require --allow-live"):
        run_example("semantic-live")
    with pytest.raises(ValueError, match="Unknown"):
        run_example("unknown")
    with pytest.raises(ValueError, match="Unknown"):
        make_sampler("unknown", 0)
    for invalid in [0, True, -1, 2.5]:
        with pytest.raises(ValueError, match="positive integer"):
            run_example(budget=invalid)
        with pytest.raises(ValueError, match="positive integer"):
            run_benchmark(seeds=[0], budget=invalid)
    for seeds in [[], [True], ["seed"]]:
        with pytest.raises(ValueError, match="integer seeds"):
            run_benchmark(seeds=seeds, budget=1)
