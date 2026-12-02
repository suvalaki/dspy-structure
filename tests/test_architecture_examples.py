"""Complete example domains preserve nested behavior and stop before exhaustion."""

import optuna

from benchmarks.run import run_benchmark
from examples.nested import Task, architecture_catalog, make_architecture_registry, make_registry, run_example


def test_flat_example_architectures_replay_the_same_nested_classes_and_behavior():
    components = make_registry()
    flat = make_architecture_registry(components)
    catalog = architecture_catalog()
    assert len(catalog) == len(flat.candidates(Task)) == 11
    for identifier, params in catalog.items():
        nested = components.build(Task, optuna.trial.FixedTrial(params), base=0)
        trial = optuna.trial.FixedTrial({"root": identifier})
        replayed = flat.build(Task, trial, base=0)
        assert type(replayed) is type(nested)
        assert trial.params == {"root": identifier}
        assert [replayed(x=value).y for value in range(1, 6)] == [nested(x=value).y for value in range(1, 6)]


def test_uniform_decision_example_completes_all_architectures_without_an_extra_failed_trial():
    result = run_example("semantic-mock", seed=7, budget=14)
    assert result["trials"] == result["unique_architectures"] == 11
    assert result["termination"] == "catalog_exhausted"
    assert result["mock_decision_http_calls"] == 10  # Final remaining choice needs no model.
    assert result["output"] == result["replayed_output"]


def test_benchmark_declares_the_repeat_policy_and_keeps_native_baselines_native():
    result = run_benchmark(seeds=[0], budget=12)
    assert result["conditions"]["protocol"] == "synthetic_complete_architecture_v2"
    assert len(result["conditions"]["architecture_catalog"]) == 11
    assert len(result["exhaustive_reference"]) == 11
    for record in result["runs"]:
        if record["policy"].startswith("semantic_mock"):
            assert record["trials"] == record["unique_architectures"] == 11
            assert record["decision_calls"] == record["mock_http_requests"] == 10
            assert record["termination"] == "catalog_exhausted"
        else:
            assert record["trials"] == 12 and record["termination"] == "attempt_limit"
    assert all(set(trial["params"]) == {"root"} for trial in result["trials"])
