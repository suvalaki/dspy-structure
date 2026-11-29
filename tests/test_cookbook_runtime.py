"""Offline native evaluation and bounded cookbook selection/reporting behavior."""

import hashlib
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import dspy
import optuna
import pytest
from dspy.utils.dummies import DummyLM

from dspy_structure import ComponentRegistry, TypedModule
from dspy_structure.budget import MetricBudget
from dspy_structure.scoring import EvaluationContext
from dspy_structure_cookbook import ollama, run
from dspy_structure_cookbook.common import Recipe


class RootContract(dspy.Signature):
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class ChildContract(dspy.Signature):
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class YesChild(TypedModule[ChildContract]):
    def forward(self, context, question):
        return dspy.Prediction(answer="yes")


class Direct(TypedModule[RootContract]):
    def forward(self, context, question):
        return dspy.Prediction(answer="no")


class Decomposed(TypedModule[RootContract]):
    def __init__(self):
        super().__init__()
        self.child = YesChild()

    def forward(self, context, question):
        return self.child(context=context, question=question)


class Reviewed(TypedModule[RootContract]):
    def __init__(self):
        super().__init__()
        self.draft = YesChild()
        self.review = YesChild()

    def forward(self, context, question):
        self.draft(context=context, question=question)
        return self.review(context=context, question=question)


def examples(split, size=3):
    return [
        dspy.Example(
            context="Fixture passage",
            question=f"Fixture question {index}",
            answer="yes",
            gold_answers=["yes"],
            example_id=f"{split}-{index}",
            source_split=split,
        ).with_inputs("context", "question")
        for index in range(size)
    ]


def recipe_with_metric(metric):
    registry = ComponentRegistry()
    for component_id, module_class in (("direct", Direct), ("decomposed", Decomposed), ("reviewed", Reviewed)):
        registry.register(RootContract, module_class, id=component_id)
    return Recipe(
        name="boolq",
        title="Offline fixture portfolio",
        registry=registry,
        student=dspy.Predict(RootContract),
        metric=metric,
        metric_name="Accuracy percent",
        references={name: {"root": name} for name in ("direct", "decomposed", "reviewed")},
        topology={"direct": "direct", "decomposed": "root -> child", "reviewed": "root -> draft/review"},
    )


@pytest.fixture
def fake_ollama(monkeypatch):
    calls = []
    model = {"name": "fixture:3b", "digest": "fixture-digest", "size": 123, "details": {"family": "fixture"}}
    responses = {"/api/tags": {"models": [model]}, "/api/version": {"version": "fixture-version"}}

    def urlopen(url, *, timeout):
        calls.append((url, timeout))
        route = "/api/tags" if url.endswith("/api/tags") else "/api/version"
        return io.BytesIO(json.dumps(responses[route]).encode())

    monkeypatch.setattr(ollama.urllib.request, "urlopen", urlopen)
    return model, responses, calls


@pytest.mark.parametrize("base", ["http://localhost:11434", "http://localhost:11434/v1/", "https://localhost:11434/"])
def test_ollama_metadata_checks_installed_local_identity_and_server_version(base, fake_ollama):
    model, _, calls = fake_ollama
    metadata = ollama.ollama_metadata(base, "fixture:3b")
    origin = base.rstrip("/").removesuffix("/v1")
    assert metadata == {"origin": origin, "server_version": "fixture-version", "model": model}
    assert calls == [(origin + "/api/tags", 15), (origin + "/api/version", 15)]


@pytest.mark.parametrize("remote", [{"remote_model": "remote"}, {"remote_host": "https://remote.invalid"}])
def test_ollama_remote_backed_records_are_rejected_without_version_request(remote, fake_ollama):
    model, _, calls = fake_ollama
    model.update(remote)
    with pytest.raises(ValueError, match="downloaded local model"):
        ollama.ollama_metadata("http://localhost:11434", "fixture:3b")
    assert len(calls) == 1


def test_ollama_cloud_tag_is_rejected_even_if_tag_record_has_no_remote_fields(fake_ollama):
    model, _, calls = fake_ollama
    model["name"] = "fixture:cloud"
    with pytest.raises(ValueError, match="not a cloud tag"):
        ollama.ollama_metadata("http://localhost:11434", "fixture:cloud")
    assert len(calls) == 1


def test_missing_local_model_is_rejected_without_silent_pull_or_version_request(fake_ollama):
    _, _, calls = fake_ollama
    with pytest.raises(ValueError, match="not installed; pull it with Ollama first"):
        ollama.ollama_metadata("http://localhost:11434", "missing:3b")
    assert len(calls) == 1


@pytest.mark.parametrize(
    "url",
    [
        "localhost:11434",
        "file:///tmp/ollama",
        "ftp://localhost",
        "http:///missing-host",
        "http://host?q=1",
        "https://host/#fragment",
    ],
)
def test_invalid_ollama_urls_fail_before_any_request(url, fake_ollama):
    _, _, calls = fake_ollama
    with pytest.raises(ValueError, match="HTTP"):
        ollama.ollama_metadata(url, "fixture:3b")
    assert calls == []


def test_usage_summary_separates_logical_failures_cached_or_unreported_history_and_token_fields():
    lm = SimpleNamespace(
        history=[
            {"usage": {"prompt_tokens": 9999}},
            {"usage": {"prompt_tokens": 10, "completion_tokens": 3}},
            {"usage": {"input_tokens": 7, "output_tokens": 2}},
            {"usage": {"prompt_tokens": 0, "input_tokens": 100, "completion_tokens": 0, "output_tokens": 100}},
            {"usage": {}},
            {"usage": None},
        ]
    )
    counter = SimpleNamespace(calls=11, failures=3)
    assert run.usage_since(lm, counter, (5, 1, 1)) == {
        "logical_lm_calls": 6,
        "failed_logical_lm_calls": 2,
        "successful_calls_with_usage": 3,
        "cache_or_unreported_usage_calls": 2,
        "prompt_tokens_reported": 17,
        "completion_tokens_reported": 5,
    }
    assert run.usage_since(lm, counter, (11, 3, len(lm.history))) == {
        "logical_lm_calls": 0,
        "failed_logical_lm_calls": 0,
        "successful_calls_with_usage": 0,
        "cache_or_unreported_usage_calls": 0,
        "prompt_tokens_reported": 0,
        "completion_tokens_reported": 0,
    }


def test_native_callback_counter_counts_attempts_failures_and_periodic_progress(caplog):
    caplog.set_level("INFO")
    counter = run.CallCounter(report_every=2)

    def attempt(index):
        counter.on_lm_start(str(index), None, {})
        counter.on_lm_end(str(index), None, RuntimeError("fixture") if index % 2 else None)

    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(attempt, range(6)))
    assert counter.calls == 6
    assert counter.failures == 3
    assert "Task LM logical calls: 6" in caplog.text


def test_native_dummy_lm_evaluation_counts_real_callbacks_metrics_and_per_row_predictions():
    rows = examples("selection")
    lm = DummyLM([{"answer": "yes"}] * len(rows))
    counter = run.CallCounter()
    lm.callbacks = [counter]
    metric_invocations = []

    def metric(example, prediction):
        metric_invocations.append(example.example_id)
        return float(example.answer == prediction.answer)

    recipe = SimpleNamespace(name="boolq", metric=metric)
    with dspy.context(lm=lm):
        measured = run.evaluate(dspy.Predict(RootContract), rows, recipe, lm, counter)
    assert measured["quality_percent"] == 100.0
    assert measured["metric_calls"] == len(rows)
    assert measured["logical_lm_calls"] == len(rows)
    assert measured["mean_logical_lm_calls"] == 1.0
    assert measured["prediction_failures"] == measured["failed_logical_lm_calls"] == 0
    assert metric_invocations == [row.example_id for row in rows]
    assert measured["rows"] == [{"example_id": row.example_id, "prediction": "yes", "score": 1.0} for row in rows]


def test_native_program_failure_has_no_metric_invocation_and_records_failure_row():
    class Failure(dspy.Module):
        def forward(self, context, question):
            raise RuntimeError("Fixture task failure")

    recipe = SimpleNamespace(name="boolq", metric=lambda example, prediction: 1.0)
    measured = run.evaluate(Failure(), examples("selection", 1), recipe, SimpleNamespace(history=[]), run.CallCounter())
    assert measured["quality_percent"] == 0.0
    assert measured["metric_calls"] == 0
    assert measured["prediction_failures"] == 1
    assert measured["rows"][0]["prediction"] is None
    assert "failure_score=0" in measured["rows"][0]["error"]


def test_cookbook_scoring_reserves_counts_actual_metric_calls_and_penalizes_native_logical_calls():
    rows = examples("selection")
    counter = run.CallCounter()
    lm = DummyLM([{"answer": "yes"}] * len(rows))
    lm.callbacks = [counter]
    attempts = []

    def metric(example, prediction):
        attempts.append(example.example_id)
        return float(example.answer == prediction.answer)

    recipe = SimpleNamespace(name="boolq", metric=metric)
    scoring = run.CookbookScoring(recipe, lm, counter, call_penalty=2)
    context = EvaluationContext(rows, rows)
    assert scoring.estimate_metric_calls(context) == len(rows)
    budget = MetricBudget(len(rows))
    with budget.reserve(scoring.estimate_metric_calls(context)) as reservation, dspy.context(lm=lm):
        result = scoring.score(dspy.Predict(RootContract), EvaluationContext(rows, rows, budget=reservation))
    assert result.objective == 98.0
    assert result.observations["metric_calls"] == budget.used == len(attempts) == len(rows)
    assert result.observations["logical_lm_calls"] == len(rows)
    assert budget.remaining == 0


def test_metric_exceptions_still_spend_native_evaluation_budget():
    rows = examples("selection", 1)
    budget = MetricBudget(1)

    def broken_metric(example, prediction):
        raise ValueError("Fixture metric failure")

    recipe = SimpleNamespace(name="boolq", metric=broken_metric)
    scorer = run.CookbookScoring(recipe, SimpleNamespace(history=[]), run.CallCounter(), call_penalty=0)
    with budget.reserve(1) as reservation:
        result = scorer.score(Decomposed(), EvaluationContext(rows, rows, budget=reservation))
    assert budget.used == result.observations["metric_calls"] == 1
    assert result.objective == 0.0


def test_squad_evaluation_records_secondary_exact_match_separately_from_token_f1():
    from dspy_structure_cookbook.data import metric_for

    class Answer(dspy.Module):
        def forward(self, context, question):
            return dspy.Prediction(answer="red blue blue" if question == "partial" else "The NEW York!")

    rows = [
        dspy.Example(
            context="fixture", question=question, answer=gold, gold_answers=[gold], example_id=question
        ).with_inputs("context", "question")
        for question, gold in (("partial", "red blue"), ("exact", "New York"))
    ]
    from dspy_structure_cookbook_squad.data import exact_match

    recipe = SimpleNamespace(name="squad", metric=metric_for("squad"), extra_metrics={"exact_match": exact_match})
    measured = run.evaluate(Answer(), rows, recipe, SimpleNamespace(history=[]), run.CallCounter())
    assert measured["quality_percent"] == 90.0
    assert measured["exact_match_percent"] == 50.0
    assert [row["exact_match"] for row in measured["rows"]] == [0.0, 1.0]


def test_squad_failed_prediction_receives_no_empty_normalization_exact_match_credit():
    from dspy_structure_cookbook.data import metric_for

    class Failure(dspy.Module):
        def forward(self, context, question):
            raise RuntimeError("Fixture task failure")

    row = dspy.Example(
        context="Fixture passage", question="Question?", answer="the", gold_answers=["the"], example_id="failed"
    ).with_inputs("context", "question")
    from dspy_structure_cookbook_squad.data import exact_match

    recipe = SimpleNamespace(name="squad", metric=metric_for("squad"), extra_metrics={"exact_match": exact_match})
    measured = run.evaluate(Failure(), [row], recipe, SimpleNamespace(history=[]), run.CallCounter())
    assert measured["quality_percent"] == measured["exact_match_percent"] == 0.0
    assert measured["prediction_failures"] == 1
    assert measured["rows"][0]["prediction"] is None
    assert measured["rows"][0]["exact_match"] == 0.0


@pytest.mark.parametrize("sampler_name", ["random", "tpe"])
def test_recipe_uses_native_search_only_on_selection_then_holds_out_fixed_programs_and_replays(
    sampler_name, tmp_path, monkeypatch
):
    selection, heldout = examples("selection", 2), examples("heldout", 3)
    destination = tmp_path / "boolq" / f"{sampler_name}-seed7.json"
    phases, sampler_events = [], []

    def metric(example, prediction):
        phases.append(example.source_split)
        current = json.loads(destination.read_text(encoding="utf-8"))
        if example.source_split == "heldout":
            assert current["status"] == "heldout_in_progress"
            assert len(current["trials"]) == 4
            assert all(trial["state"] == "COMPLETE" for trial in current["trials"])
        else:
            assert "heldout" not in phases
        return float(example.answer == prediction.answer)

    recipe = recipe_with_metric(metric)
    provenance = {"fixture": True, "selection": {"ids": [row.example_id for row in selection]}}
    monkeypatch.setattr(run, "build_recipe", lambda name: recipe)

    def load(name, **kwargs):
        assert name == "boolq"
        assert kwargs == {"selection_size": 2, "test_size": 3, "seed": 7}
        return selection, heldout, provenance

    monkeypatch.setattr(run, "load_splits", load)

    def observe_sampler(original):
        def observed(self, *args, **kwargs):
            assert "heldout" not in phases
            sampler_events.append(type(self).__name__)
            return original(self, *args, **kwargs)

        return observed

    for sampler_class in (optuna.samplers.RandomSampler, optuna.samplers.TPESampler):
        for method in ("sample_independent", "sample_relative"):
            monkeypatch.setattr(sampler_class, method, observe_sampler(getattr(sampler_class, method)))
    counter, lm = run.CallCounter(), SimpleNamespace(history=[])
    report = run.run_recipe(
        "boolq",
        lm=lm,
        counter=counter,
        metadata={"model": {"digest": "fixture-digest"}},
        selection_size=2,
        test_size=3,
        seed=7,
        trials=4,
        sampler_name=sampler_name,
        call_penalty=0,
        output=tmp_path,
    )
    assert sampler_events
    assert report["status"] == "complete"
    assert json.loads(destination.read_text(encoding="utf-8")) == report
    assert report["dataset"] == provenance
    assert report["selection_metric_calls"] == report["metric_call_limit"] == 8
    assert report["heldout_metric_calls"] == 12
    assert phases == ["selection"] * 8 + ["heldout"] * 12
    assert report["best_params"]["root"] in {"decomposed", "reviewed"}
    assert report["best_selection_objective"] == 100.0
    assert report["heldout_references"]["direct"]["quality_percent"] == 0.0
    assert report["heldout_selected"]["quality_percent"] == 100.0
    assert report["heldout_delta_vs_direct"] == 100.0
    assert report["replay_verified"] is True
    assert len(report["trials"]) == 4
    assert all(trial["metric_calls"] == 2 for trial in report["trials"])
    assert all(trial["observations"]["metric_calls"] == 2 for trial in report["trials"])
    assert {trial["params"]["root"] for trial in report["trials"]} == {"direct", "decomposed", "reviewed"}


def test_recipe_checkpoints_native_failed_trial_before_propagating_constructor_failure(tmp_path, monkeypatch):
    class Broken(TypedModule[RootContract]):
        def __init__(self):
            raise RuntimeError("Fixture construction failure")

    recipe = recipe_with_metric(lambda example, prediction: 1.0)
    recipe.registry.clear()
    recipe.registry.register(RootContract, Broken, id="direct")
    recipe.registry.register(RootContract, Decomposed, id="decomposed")
    recipe.registry.register(RootContract, Reviewed, id="reviewed")
    monkeypatch.setattr(run, "build_recipe", lambda name: recipe)
    monkeypatch.setattr(
        run, "load_splits", lambda name, **kwargs: (examples("selection", 1), examples("heldout", 1), {})
    )
    with pytest.raises(RuntimeError, match="Fixture construction failure"):
        run.run_recipe(
            "boolq",
            lm=SimpleNamespace(history=[]),
            counter=run.CallCounter(),
            metadata={"model": {"digest": "fixture"}},
            selection_size=1,
            test_size=1,
            seed=7,
            trials=3,
            sampler_name="random",
            call_penalty=0,
            output=tmp_path,
        )
    report = json.loads((tmp_path / "boolq" / "random-seed7.json").read_text(encoding="utf-8"))
    assert report["trials"][0]["state"] == "FAIL"
    assert report["trials"][0]["params"] == {"root": "direct"}
    assert report["trials"][0]["objective"] is None
    assert "heldout_selected" not in report


def test_cli_list_and_import_are_safe_without_network_or_dataset_loading():
    script = """
import sys
import urllib.request
def forbidden(*args, **kwargs):
    raise AssertionError("Offline import/list must not access a provider")
urllib.request.urlopen = forbidden
from dspy_structure_cookbook import ollama, run
assert "datasets" not in sys.modules
run.load_splits = forbidden
run.build_recipe = forbidden
sys.argv = ["cookbook", "--list"]
run.main()
"""
    completed = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, timeout=30)
    assert completed.stdout.splitlines() == list(run.TASKS)


@pytest.mark.parametrize("name", list(run.TASKS))
def test_installed_task_cli_runs_outside_repository_without_loading_data(name, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "dspy_structure_cookbook_" + name, "--list"],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.stdout.splitlines() == [name]


def test_source_snapshot_and_historical_reports_keep_their_original_bytes():
    repository = Path(__file__).resolve().parents[1]
    archive = repository / "evidence/cookbook/source-snapshot"
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["sources"]) == len(manifest["historical_reports"]) == 10
    for record in manifest["sources"]:
        content = (archive / record["snapshot_path"]).read_bytes()
        assert len(content) == record["bytes"]
        assert hashlib.sha256(content).hexdigest() == record["sha256"]
    for record in manifest["historical_reports"]:
        assert hashlib.sha256((repository / record["path"]).read_bytes()).hexdigest() == record["sha256"]


def test_interrupted_report_replacement_preserves_previous_json_and_cleans_temporary_file(tmp_path, monkeypatch):
    destination = tmp_path / "report.json"
    run.write_report({"status": "retained"}, destination)
    original = destination.read_bytes()

    def interrupted(source, target):
        assert source.parent == destination.parent
        assert json.loads(source.read_text(encoding="utf-8")) == {"status": "new"}
        raise InterruptedError("Fixture interrupted replacement")

    monkeypatch.setattr(run.os, "replace", interrupted)
    with pytest.raises(InterruptedError, match="interrupted replacement"):
        run.write_report({"status": "new"}, destination)
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]


def test_shared_runner_retains_semantic_sampler_diagnostics_and_stops_selecting_before_holdout(tmp_path, monkeypatch):
    from dspy_structure import DecisionSampler
    from tests.test_upstream_decision import install_provider_response, provider_lm

    requests = install_provider_response(monkeypatch, {"direct": 0.0, "decomposed": 1.0, "reviewed": 0.0})
    selector_lm = provider_lm("generative")
    sampler = DecisionSampler(lm=selector_lm, seed=7)
    recipe = recipe_with_metric(lambda example, prediction: float(example.answer == prediction.answer))
    monkeypatch.setattr(run, "build_recipe", lambda name: recipe)
    monkeypatch.setattr(
        run, "load_splits", lambda name, **kwargs: (examples("selection", 1), examples("heldout", 1), {})
    )
    try:
        report = run.run_recipe(
            "boolq",
            lm=SimpleNamespace(history=[]),
            counter=run.CallCounter(),
            metadata={"model": {"digest": "fixture"}},
            selection_size=1,
            test_size=1,
            seed=7,
            trials=4,
            sampler_name="decision",
            sampler=sampler,
            call_penalty=0,
            output=tmp_path,
        )
        assert report["decision_calls_selection"] == report["decision_calls_after_assessment"] == len(requests) == 1
        assert report["conditions"]["tpe_startup_trials"] is None
        assert report["trials"][3]["semantic_decisions"]["root"]["selected"] == "decomposed"
        assert report["best_params"] == {"root": "decomposed"}
        assert sampler._session is None
    finally:
        selector_lm.close()
