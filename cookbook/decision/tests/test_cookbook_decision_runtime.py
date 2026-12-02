"""Exercise decision cookbook providers and native Optuna without live requests."""

import copy
import csv
import io
import json
import os
import subprocess
import sys
import urllib.request
from types import SimpleNamespace

import dspy
import optuna
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse
from pydantic import SecretStr, ValidationError

from dspy_structure import DecisionSampler
from dspy_structure_cookbook import run as shared
from dspy_structure_cookbook.common import Recipe
from dspy_structure_cookbook.settings import (
    DecisionLMSettings,
    LMSettings,
    build_decision_lm,
    resolve_credentials,
)
from dspy_structure_cookbook_decision import provider, run
from dspy_structure_cookbook_decision.settings import DecisionSettings


@pytest.fixture(autouse=True)
def no_unmocked_url_or_dataset_requests(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime tests must mock every URL and dataset-loading boundary")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr("dspy_structure_cookbook.data._load_dataset", forbidden)
    # Native LiteLLM's development import must never discover the real repository
    # .env during an offline test. The subprocess regression below uses a fake.
    monkeypatch.setenv("LITELLM_MODE", "PRODUCTION")


def partitions():
    selection = [
        dspy.Example(
            context=f"SELECTION_PASSAGE_{index}: the athlete won.",
            question=f"SELECTION_QUESTION_{index}: did the athlete win?",
            answer="yes",
            gold_answers=["yes"],
            example_id=f"boolq:validation:{index}",
            source_split="validation",
        ).with_inputs("context", "question")
        for index in range(2)
    ]
    heldout = [
        dspy.Example(
            context="HELDOUT_PASSAGE_NEVER_IN_SELECTOR_CONTEXT",
            question="HELDOUT_QUESTION_NEVER_IN_SELECTOR_CONTEXT",
            answer="yes",
            gold_answers=["yes"],
            example_id="boolq:validation:900",
            source_split="validation",
        ).with_inputs("context", "question")
    ]
    provenance = {
        "task": "boolq",
        "dataset": "google/boolq",
        "revision": "35b264d03638db9f4ce671b711558bf7ff0f80d5",
        "selection": {"source_split": "validation", "example_ids": [row.example_id for row in selection]},
        "test": {"source_split": "validation", "example_ids": [row.example_id for row in heldout]},
    }
    return selection, heldout, provenance


def safe_identity():
    return {
        "huggingface_repository": provider.HF_REPOSITORY,
        "huggingface_revision": provider.HF_REVISION,
        "ollama_tag": provider.TASK_MODEL,
        "model_digest": "fixture-local-digest",
        "quantization": "Q4_K_M",
        "provider": "local Ollama",
    }


def install_native_providers(monkeypatch, latest_context, *, decision_base=provider.DECISION_BASE):
    """Mock only HTTP bytes; preserve DSPy LM, adapters, callbacks and Choice."""
    requests = []

    def stream(self, request):
        payload = json.loads(request.body)
        semantic = request.url.startswith(decision_base)
        requests.append({"url": request.url, "payload": payload, "headers": dict(request.headers)})
        if semantic:
            context = latest_context()
            assert context == payload["state"]["inputs"]["evidence"]
            ids = list(payload["questions"]["selection"]["criteria"])
            chosen = "decomposed" if "decomposed" in ids else "supporting-quotes"
            assert request.url.endswith("/v1/systemone")
            assert "messages" not in payload and "temperature" not in payload and "max_tokens" not in payload
            body = {
                "model": payload["model"],
                "answers": {
                    "selection": {
                        "type": "choice",
                        "choice": chosen,
                        "probabilities": {name: float(name == chosen) for name in ids},
                        "confidence": 1.0,
                    }
                },
            }
            prompt_tokens, completion_tokens = 23, 29
        else:
            content = {"answer": "yes", "notes": "Fixture supporting passage evidence."}
            prompt_tokens, completion_tokens = 11, 13
            response_content = json.dumps(content)
            body = {
                "id": "offline-native-cookbook",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": response_content},
                        "finish_reason": "stop",
                    }
                ],
            }
        body["usage"] = (
            {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}
            if semantic
            else {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        )
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("Content-Type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter([json.dumps(body).encode()]),
            release=lambda consumed: None,
        )

    monkeypatch.setattr(StdlibTransport, "stream", stream)
    return requests


def local_native_lm(counter):
    return dspy.LM(
        "openai/gpt-4o-mini",
        model_type="chat",
        engine="lm15",
        api_base="http://127.0.0.1:11435/v1",
        api_key="ollama",
        cache=False,
        num_retries=0,
        callbacks=[counter],
    )


def test_default_cli_and_import_are_offline_and_do_not_read_dotenv(tmp_path):
    script = """
import json
import sys
import urllib.request
def forbidden(*args, **kwargs):
    raise AssertionError("Offline description must not load data, credentials or providers")
urllib.request.urlopen = forbidden
from dspy_structure_cookbook_decision import provider, run
assert 'datasets' not in sys.modules
run.load_splits = forbidden
run.build_decision_lm = forbidden
sys.argv = ['decision-cookbook']
run.main()
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30
    )
    described = json.loads(completed.stdout)
    assert described["task"] == "BoolQ"
    assert described["task_model"] == provider.TASK_MODEL
    assert described["decision_model"] == provider.DECISION_MODEL
    assert described["policies"] == list(run.POLICIES)
    assert "--run" in described["live_opt_in"]


def test_decision_settings_keep_historical_methodology_and_isolate_instance_defaults():
    first, second = DecisionSettings(), DecisionSettings()
    assert (first.selection_size, first.test_size, first.trials, first.seed) == (8, 16, 8, 7)
    assert first.task.model == provider.TASK_MODEL
    assert first.decision.model == provider.DECISION_MODEL
    assert first.task is not second.task and first.decision is not second.decision
    first.policies.clear()
    assert second.policies == list(run.POLICIES)
    assert not first.run and not first.use_env and first.env_file is None
    assert not first.verify_pinned_ollama
    assert "sampler" not in first.model_dump()
    assert first.output.as_posix() == "evidence/cookbook-decision-runs"


@pytest.mark.parametrize(
    "settings,diagnostic",
    [
        ({"verify_pinned_ollama": True, "task": {"model": "other-model"}}, "exact historical"),
    ],
)
def test_provider_specific_checks_reject_mismatched_configuration(settings, diagnostic):
    with pytest.raises(ValidationError, match=diagnostic):
        DecisionSettings(**settings)


def test_decision_execution_requires_an_explicit_model_before_client_construction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Placeholder validation must not create a model client")

    monkeypatch.setattr(dspy, "LM", forbidden)
    with pytest.raises(ValidationError, match="explicit native decision model ID"):
        DecisionSettings(run=True)
    configured = DecisionSettings(run=True, decision=DecisionLMSettings(model="installed-local-model"))
    assert configured.decision.model == "installed-local-model"


@pytest.mark.parametrize("options", [{}, {"run": True, "list": True}, {"run": True, "policies": ["random", "tpe"]}])
def test_inspection_and_nonsampling_policies_need_no_decision_model(options):
    assert DecisionSettings(**options).decision.model == "decision-model"


def test_native_pydantic_cli_and_environment_partial_overrides_preserve_each_models_defaults(monkeypatch):
    captured = []
    monkeypatch.setattr(run, "execute", captured.append)
    run.main(["--task.temperature", "0.25", "--decision.timeout", "75"])
    cli = captured.pop()
    assert cli.task.model == provider.TASK_MODEL
    assert cli.task.base_url == "http://127.0.0.1:11435/v1"
    assert cli.task.temperature == 0.25
    assert cli.decision.model == provider.DECISION_MODEL
    assert cli.decision.base_url == provider.DECISION_BASE
    assert cli.decision.timeout == 75
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__TIMEOUT", "42")
    monkeypatch.setenv("DSPY_COOKBOOK_DECISION__TIMEOUT", "51")
    before = dict(os.environ)
    run.main(["--run", "--decision.model", "nimble", "--use-env"])
    environment = captured.pop()
    assert environment.task.timeout == 42 and environment.task.model == provider.TASK_MODEL
    assert environment.task.base_url == "http://127.0.0.1:11435/v1"
    assert environment.decision.timeout == 51 and environment.decision.model == "nimble"
    assert environment.decision.base_url == provider.DECISION_BASE
    assert dict(os.environ) == before


def test_named_task_credential_overrides_anonymous_default_without_changing_selector_credentials(monkeypatch):
    captured = []
    monkeypatch.setattr(run, "execute", captured.append)
    monkeypatch.setenv("MY_TASK_KEY", "task-secret-from-explicit-source")
    monkeypatch.setenv("OPENAI_API_KEY", "selector-secret-from-explicit-source")
    before = dict(os.environ)
    run.main(
        [
            "--run",
            "--decision.model",
            "nimble",
            "--use-env",
            "--task.base-url",
            "https://task.example/v1",
            "--task.api-key-env",
            "MY_TASK_KEY",
            "--decision.api-key-env",
            "OPENAI_API_KEY",
        ]
    )
    configured = captured.pop()
    assert configured.task.api_key is None and configured.decision.api_key is None
    resolved = resolve_credentials(configured)
    assert resolved.task.api_key.get_secret_value() == "task-secret-from-explicit-source"
    assert resolved.decision.api_key.get_secret_value() == "selector-secret-from-explicit-source"
    assert configured.task.api_key is None and configured.decision.api_key is None
    assert dict(os.environ) == before
    assert "secret-from" not in json.dumps(resolved.model_dump(mode="json"))


def test_native_cli_help_is_offline_with_explicit_unread_missing_env_file(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Help must not execute the application or resolve credentials")

    monkeypatch.setattr(run, "execute", forbidden)
    monkeypatch.setattr(run, "resolve_credentials", forbidden)
    with pytest.raises(SystemExit) as stopped:
        run.main(["--run", "--decision.model", "nimble", "--env-file", str(tmp_path / "missing.env"), "--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "--task.model" in help_text and "--decision.base-url" in help_text
    assert "--verify-pinned-ollama" in help_text and "--openrouter-catalog" not in help_text
    assert "--decision.temperature" not in help_text
    assert "--sampler" not in help_text


@pytest.mark.parametrize("separator", ["-", ":"])
def test_task_model_verification_checks_exact_pinned_blob_without_credentials(monkeypatch, separator):
    requests = []
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-env-secret-not-for-ollama")

    def response(request, *, timeout):
        requests.append((request, timeout))
        return io.BytesIO(
            json.dumps(
                {
                    "modelfile": f"# Ollama generated\nFROM /root/.ollama/models/blobs/sha256{separator}{provider.HF_MODEL_SHA256}\n",
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", response)
    assert provider.verify_task_model("http://127.0.0.1:11435/") == provider.HF_MODEL_SHA256
    request, timeout = requests[0]
    assert request.full_url == "http://127.0.0.1:11435/api/show"
    assert json.loads(request.data) == {"model": provider.TASK_MODEL}
    assert timeout == 30
    assert "fixture-env-secret" not in json.dumps(request.headers)


@pytest.mark.parametrize("modelfile", [None, "", "FROM missing-blob", "FROM sha256-" + "f" * 64])
def test_task_model_verification_rejects_missing_or_changed_huggingface_blob(monkeypatch, modelfile):
    # Missing field is distinct from a present but unrecognized Modelfile line.
    body = {} if modelfile is None else {"modelfile": modelfile}
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps(body).encode()))
    with pytest.raises(ValueError, match="pinned Hugging Face GGUF SHA256"):
        provider.verify_task_model("http://127.0.0.1:11435")


def test_source_provenance_rejects_modules_without_backing_files(monkeypatch):
    monkeypatch.setattr(run, "import_module", lambda name: SimpleNamespace(__file__=None))
    with pytest.raises(ValueError, match="file-backed module"):
        run._source_digest("test.module")


@pytest.mark.parametrize(
    "policy,expected_type", [("random", optuna.samplers.RandomSampler), ("tpe", optuna.samplers.TPESampler)]
)
def test_raw_native_policies_do_not_require_selector_or_context_callback(policy, expected_type):
    sampler = run.make_sampler(
        policy,
        selector=None,
        selection=None,
        provenance=None,
        task_model=None,
        call_penalty=0,
        seed=7,
        capture=None,
    )
    assert type(sampler) is expected_type


def test_unknown_policy_is_rejected_without_provider_work():
    with pytest.raises(ValueError, match="Unknown"):
        run.make_sampler(
            "not-a-policy",
            selector=None,
            selection=None,
            provenance=None,
            task_model=None,
            call_penalty=0,
            seed=7,
            capture=None,
        )


@pytest.mark.parametrize("policy,with_history", [("decision", True), ("decision-no-history", False)])
def test_native_decision_sampling_has_bounded_real_context_history_callbacks_and_nested_diagnostics(
    tmp_path, monkeypatch, policy, with_history
):
    selection, heldout, provenance = partitions()
    capture = run.CaptureContext()
    requests = install_native_providers(monkeypatch, lambda: capture.records[-1]["context"])
    selector_counter, task_counter = shared.CallCounter(), shared.CallCounter()
    selector = build_decision_lm(
        DecisionLMSettings(
            model=provider.DECISION_MODEL, base_url=provider.DECISION_BASE, api_key=SecretStr("fixture-router-key")
        ),
        callbacks=[selector_counter],
    )
    task_lm = local_native_lm(task_counter)
    sampler = run.make_sampler(
        policy,
        selector=selector,
        selection=selection,
        provenance=provenance,
        task_model=safe_identity(),
        call_penalty=0,
        seed=7,
        capture=capture,
    )
    assert isinstance(sampler, DecisionSampler)
    monkeypatch.setattr(Recipe, "load_splits", lambda self, **kwargs: (selection, heldout, provenance))
    try:
        with dspy.context(lm=task_lm, adapter=dspy.JSONAdapter()):
            report = shared.run_recipe(
                run.build(),
                lm=task_lm,
                counter=task_counter,
                metadata={"model": {"digest": "fixture-local-digest"}},
                selection_size=2,
                test_size=1,
                seed=7,
                trials=5,
                sampler_name=policy,
                sampler=sampler,
                call_penalty=0,
                output=tmp_path,
            )
            assert dspy.settings.lm is task_lm
        assert report["status"] == "complete"
        assert report["selection_metric_calls"] == 10
        assert report["heldout_metric_calls"] == 4
        assert report["decision_calls_selection"] == report["decision_calls_after_assessment"] == 4
        assert selector_counter.calls == sampler.decision_calls == len(capture.records) == 4
        semantic_requests = [record for record in requests if record["url"].startswith(provider.DECISION_BASE)]
        for record, request in zip(capture.records, semantic_requests, strict=True):
            context = record["context"]
            assert "task" in context
            assert "candidates" not in context
            assert all(value is not None for value in request["payload"]["questions"]["selection"]["criteria"].values())
            assert bool(context["history"]) is with_history
            assert "HELDOUT_" not in json.dumps(context)
            assert context["task"]["dataset"]["selection_count"] == 2
            assert context["task"]["objective"]["call_penalty"] == 0
            assert context["task"]["selection_demonstrations"][0]["expected_answer"] == "yes"
        roots = [record["context"] for record in capture.records if record["context"]["parameter_id"] == "root"]
        if with_history:
            assert [len(context["history"]) for context in roots] == [3, 4]
        child = capture.records[1]["context"]
        assert child["selections"] == {"root": "decomposed"}
        assert list(semantic_requests[1]["payload"]["questions"]["selection"]["criteria"]) == [
            "supporting-quotes",
            "counter-evidence",
        ]
        diagnostics = report["trials"][3]["semantic_decisions"]
        assert diagnostics["root"]["selected"] == "decomposed"
        assert diagnostics["root::decomposed.a:evidence"]["selected"] == "supporting-quotes"
        task_requests = [record for record in requests if not record["url"].startswith(provider.DECISION_BASE)]
        assert len(semantic_requests) == 4 and task_requests
        assert all(record["payload"]["model"] == provider.DECISION_MODEL for record in semantic_requests)
        assert all(record["payload"]["model"] == "gpt-4o-mini" for record in task_requests)
        assert all("fixture-router-key" not in json.dumps(record) for record in task_requests)
        selector_usage = shared.usage_since(selector, selector_counter, (0, 0, 0))
        task_usage = shared.usage_since(task_lm, task_counter, (0, 0, 0))
        assert selector_usage["prompt_tokens_reported"] == 4 * 23
        assert selector_usage["completion_tokens_reported"] == 4 * 29
        assert task_usage["prompt_tokens_reported"] == task_counter.calls * 11
        assert task_usage["completion_tokens_reported"] == task_counter.calls * 13
        assert sampler.decisions == {}
    finally:
        selector.close()
        task_lm.close()


def measured_report(policy="decision"):
    return {
        "status": "complete",
        "conditions": {"sampler": policy},
        "heldout_references": {"direct": {"quality_percent": 50.0}},
        "heldout_selected": {"quality_percent": 75.0, "mean_logical_lm_calls": 2.0},
        "heldout_delta_vs_direct": 25.0,
        "best_params": {"root": "decomposed"},
        "selector": {
            "decision_invocations": 4,
            "logical_lm_calls": 5,
            "prompt_tokens_reported": 123,
            "completion_tokens_reported": 45,
            "estimated_cost_usd": 0.004,
        },
    }


def test_comparison_uses_recorded_quality_task_calls_and_separate_selector_usage(tmp_path):
    report = measured_report()
    before = copy.deepcopy(report)
    rows = run.comparison([report], tmp_path)
    assert report == before
    assert rows == [
        {
            "Policy": "decision",
            "Direct %": 50.0,
            "Selected %": 75.0,
            "Delta points": 25.0,
            "Root": "decomposed",
            "Task calls/example": 2.0,
            "Decision invocations": 4,
            "Decision LM starts": 5,
            "Decision prompt tokens": 123,
            "Decision completion tokens": 45,
            "Estimated selector USD": 0.004,
        }
    ]
    with (tmp_path / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert exported[0]["Task calls/example"] == "2.0"
    assert exported[0]["Decision LM starts"] == "5"


def test_incomplete_comparison_does_not_publish_partial_results(tmp_path):
    failed = measured_report("decision-no-history")
    failed["status"] = "selection_failed"
    with pytest.raises(ValueError, match="incomplete"):
        run.comparison([measured_report(), failed], tmp_path)
    assert not (tmp_path / "comparison.csv").exists()


def test_comparison_rejects_empty_experiment_collection(tmp_path):
    with pytest.raises(ValueError, match="At least one completed"):
        run.comparison([], tmp_path)


def test_comparison_atomic_replacement_retains_preceding_completed_summary(tmp_path, monkeypatch):
    run.comparison([measured_report("random")], tmp_path)
    path = tmp_path / "comparison.csv"
    previous = path.read_bytes()

    def interrupted(*args):
        raise InterruptedError("fixture CSV replacement interruption")

    monkeypatch.setattr(shared.os, "replace", interrupted)
    with pytest.raises(InterruptedError):
        run.comparison([measured_report("decision")], tmp_path)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_selector_usage_uses_actual_counter_and_history_deltas_not_task_model_costs():
    counter = shared.CallCounter()
    selector = build_decision_lm(
        DecisionLMSettings(
            model=provider.DECISION_MODEL, base_url=provider.DECISION_BASE, api_key=SecretStr("fixture-key")
        )
    )
    sampler = DecisionSampler(lm=selector, seed=7)
    try:
        selector.history.extend(
            [
                {"usage": {"prompt_tokens": 999, "completion_tokens": 999}},
                {"usage": {"input_tokens": 10, "output_tokens": 4}},
                {"usage": {}},
            ]
        )
        counter.calls, counter.failures = 7, 1
        sampler.decision_calls = 3
        used = run.selector_usage(
            selector,
            counter,
            (2, 0, 1),
            sampler,
            "fixture/router",
        )
        assert used["logical_lm_calls"] == 5 and used["failed_logical_lm_calls"] == 1
        assert used["decision_invocations"] == 3
        assert used["prompt_tokens_reported"] == 10 and used["completion_tokens_reported"] == 4
        assert used["successful_calls_with_usage"] == used["cache_or_unreported_usage_calls"] == 1
        assert used["estimated_cost_usd"] is None
        assert used["model"] == "fixture/router"
        assert "unknown" in used["cost_note"]
    finally:
        selector.close()


def test_cli_sanitizes_provider_exception_details(monkeypatch, caplog):
    def failure():
        raise RuntimeError("provider echoed fixture-private-key")

    monkeypatch.setattr(run, "main", failure)
    with pytest.raises(SystemExit) as stopped:
        run.cli()
    assert stopped.value.code == 1
    assert "RuntimeError" in caplog.text
    assert "fixture-private-key" not in caplog.text


@pytest.mark.parametrize(
    "arguments,diagnostic",
    [
        (["--selection-size", "0"], "selection_size"),
        (["--test-size", "-1"], "test_size"),
        (["--trials", "3"], "trials"),
        (["--call-penalty", "nan"], "call_penalty"),
        (["--call-penalty", "inf"], "call_penalty"),
        (["--call-penalty", "-1"], "call_penalty"),
        (["--policies", "decision,decision"], "at most once"),
        (["--policies", "[]"], "policies"),
    ],
)
def test_live_cli_validates_bounds_before_credential_or_provider_reads(monkeypatch, arguments, diagnostic):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid CLI should stop before credentials or provider calls")

    for name in ("resolve_credentials", "verify_task_model", "build_lm", "build_decision_lm"):
        monkeypatch.setattr(run, name, forbidden)
    with pytest.raises(ValidationError, match=diagnostic):
        run.main(["--run", "--decision.model", "nimble", *arguments])


def test_main_orchestrates_native_studies_with_selection_only_context_and_policy_specific_reports(
    tmp_path, monkeypatch
):
    selection, heldout, provenance = partitions()
    capture_instances = []
    original_capture = run.CaptureContext

    class ObservedCapture(original_capture):
        def __init__(self):
            super().__init__()
            capture_instances.append(self)

    requests = install_native_providers(monkeypatch, lambda: capture_instances[-1].records[-1]["context"])
    monkeypatch.setattr(run, "CaptureContext", ObservedCapture)
    monkeypatch.setattr(Recipe, "load_splits", lambda self, **kwargs: (selection, heldout, provenance))
    env_file = tmp_path / "chosen.env"
    env_file.write_text("OPENAI_API_KEY=fixture-router-key\n", encoding="utf-8")
    output = tmp_path / "reports"
    previous_environment = dict(os.environ)
    previous_cache = dspy.cache
    previous_lm = dspy.settings.lm
    run.main(
        [
            "--run",
            "--decision.model",
            "nimble",
            "--env-file",
            str(env_file),
            "--task.model",
            "gpt-4o-mini",
            "--task.base-url",
            "http://127.0.0.1:11435/v1",
            "--selection-size",
            "2",
            "--test-size",
            "1",
            "--trials",
            "5",
            "--policies",
            "random,decision,decision-no-history",
            "--output",
            str(output),
        ]
    )
    assert os.environ == previous_environment
    assert dspy.cache is previous_cache
    assert dspy.settings.lm is previous_lm
    for policy in ("random", "decision", "decision-no-history"):
        path = output / policy / "boolq" / f"{policy}-seed7.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["status"] == "complete"
        assert report["dataset"] == provenance
        assert report["conditions"]["heldout_policy"].startswith("No held-out evaluation until selection is complete")
        assert report["replay_verified"]
        assert report["heldout_metric_calls"] == 4 and report["selection_metric_calls"] == 10
        assert "HELDOUT_" not in json.dumps(report["context_records"])
        if policy == "random":
            assert report["selector"]["decision_invocations"] == report["selector"]["logical_lm_calls"] == 0
            assert report["selector"]["estimated_cost_usd"] == 0 and report["context_records"] == []
        else:
            assert report["selector"]["decision_invocations"] == report["selector"]["logical_lm_calls"] == 4
            assert report["selector"]["prompt_tokens_reported"] == 92
            assert report["selector"]["completion_tokens_reported"] == 116
            assert report["selector"]["estimated_cost_usd"] is None
            assert len(report["context_records"]) == 4
            assert bool(report["context_records"][0]["context"]["history"]) is (policy == "decision")
    with (output / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    assert all("fixture-router-key" not in path.read_text(encoding="utf-8") for path in output.rglob("*.json"))
    assert sum(record["url"].startswith(provider.DECISION_BASE) for record in requests) == 8
    task_requests = [record for record in requests if not record["url"].startswith(provider.DECISION_BASE)]
    assert task_requests
    assert all(record["payload"]["model"] == "gpt-4o-mini" for record in task_requests)
    assert all("fixture-router-key" not in json.dumps(record) for record in task_requests)
    assert not (output / ".run.lock").exists()
    with pytest.raises(FileExistsError):
        run.main(["--run", "--decision.model", "nimble", "--policies", "random", "--output", str(output)])


def test_generic_task_and_selector_endpoints_require_no_ollama_or_openrouter_administration(tmp_path, monkeypatch):
    selection, heldout, provenance = partitions()
    capture_instances = []
    original_capture = run.CaptureContext

    class ObservedCapture(original_capture):
        def __init__(self):
            super().__init__()
            capture_instances.append(self)

    def forbidden(*args, **kwargs):
        raise AssertionError("Generic compatible endpoints do not require provider administration")

    selector_base, task_base = "https://selector.example", "https://task.example/v1"
    requests = install_native_providers(
        monkeypatch, lambda: capture_instances[-1].records[-1]["context"], decision_base=selector_base
    )
    monkeypatch.setattr(run, "CaptureContext", ObservedCapture)
    monkeypatch.setattr(Recipe, "load_splits", lambda self, **kwargs: (selection, heldout, provenance))
    monkeypatch.setattr(run, "verify_task_model", forbidden)
    settings = DecisionSettings(
        run=True,
        policies=["decision"],
        task=LMSettings(model="local/task", base_url=task_base, api_key=SecretStr("task-only-key"), cache=False),
        decision=DecisionLMSettings(
            model="selectors/model", base_url=selector_base, api_key=SecretStr("selector-only-key"), cache=False
        ),
        selection_size=2,
        test_size=1,
        trials=4,
        output=tmp_path / "generic",
    )
    before = dict(os.environ)
    events = []
    reports = run.execute(settings, callbacks=[events.append])
    assert dict(os.environ) == before
    assert len(reports) == 1 and reports[0]["status"] == "complete"
    assert events[-1].kind == "complete" and events[-1].recipe == "boolq"
    assert any(event.kind == "trial" for event in events)
    task_requests = [record for record in requests if record["url"].startswith(task_base)]
    selector_requests = [record for record in requests if record["url"].startswith(selector_base)]
    assert task_requests and len(selector_requests) == 2
    assert all(record["payload"]["model"] == "local/task" for record in task_requests)
    assert all(record["payload"]["model"] == "selectors/model" for record in selector_requests)
    assert all("selector-only-key" not in json.dumps(record) for record in task_requests)
    assert all("task-only-key" not in json.dumps(record) for record in selector_requests)
    report = json.loads((settings.output / "decision/boolq/decision-seed7.json").read_text())
    assert report["selector"]["estimated_cost_usd"] is None
    assert report["environment"]["identity_note"].startswith("Configuration fingerprint")
    assert report["context_records"][0]["context"]["task"]["task_model"]["model"] == "local/task"
    assert all(
        all(key not in path.read_text() for key in ("selector-only-key", "task-only-key"))
        for path in settings.output.rglob("*.json")
    )


def test_pinned_ollama_verification_is_explicit_and_native_policies_do_not_read_selector_key(tmp_path, monkeypatch):
    selection, heldout, provenance = partitions()
    verified, built, closed = [], [], []
    monkeypatch.setattr(Recipe, "load_splits", lambda self, **kwargs: (selection, heldout, provenance))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(run, "verify_task_model", lambda origin: verified.append(origin) or provider.HF_MODEL_SHA256)

    def lm_factory(settings, **kwargs):
        built.append(settings.model)
        return SimpleNamespace(history=[], close=lambda: closed.append(settings.model))

    monkeypatch.setattr(run, "build_lm", lm_factory)

    def complete(driver):
        driver.report = measured_report("random")
        return driver.report

    monkeypatch.setattr(run.ExperimentDriver, "run", complete)
    settings = DecisionSettings(
        run=True,
        use_env=True,
        verify_pinned_ollama=True,
        policies=["random"],
        selection_size=2,
        test_size=1,
        output=tmp_path / "pinned",
    )
    run.execute(settings)
    assert verified == ["http://127.0.0.1:11435"]
    assert built == closed == [provider.TASK_MODEL]
    environment = json.loads((settings.output / "environment.json").read_text())
    assert environment["task"]["huggingface_model_sha256"] == provider.HF_MODEL_SHA256
    assert environment["task"]["huggingface_revision"] == provider.HF_REVISION
    assert environment["decision"] is None


@pytest.mark.parametrize("phase", ["selector-construction", "selection"])
def test_main_closes_models_and_retains_spent_selector_work_on_failure(tmp_path, monkeypatch, caplog, phase):
    selection, heldout, provenance = partitions()
    closed = []
    task = SimpleNamespace(history=[], close=lambda: closed.append("task"))
    monkeypatch.setattr(Recipe, "load_splits", lambda self, **kwargs: (selection, heldout, provenance))
    env_file = tmp_path / "test-only.env"
    env_file.write_text("OPENAI_API_KEY=fixture-secret-never-in-errors\n", encoding="utf-8")
    output = tmp_path / "failure-reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decision",
            "--run",
            "--decision.model",
            "nimble",
            "--env-file",
            str(env_file),
            "--policies",
            "decision",
            "--selection-size",
            "2",
            "--test-size",
            "1",
            "--trials",
            "4",
            "--output",
            str(output),
        ],
    )

    def lm_factory(settings, **kwargs):
        if settings.model == provider.TASK_MODEL:
            return task
        if phase == "selector-construction":
            raise RuntimeError("provider echoed fixture-secret-never-in-errors")
        selector = build_decision_lm(settings, **kwargs)
        native_close = selector.close

        def close():
            closed.append("selector")
            native_close()

        selector.close = close
        return selector

    def failed_selection(driver):
        sampler = driver.strategy.sampler
        selector = sampler.lm
        counter = selector.callbacks[0]
        counter.on_lm_start("successful", selector, {})
        counter.on_lm_end("successful", {}, None)
        selector.history.append({"usage": {"prompt_tokens": 23, "completion_tokens": 29}})
        counter.on_lm_start("failed", selector, {})
        counter.on_lm_end("failed", None, RuntimeError("fixture failure"))
        sampler.decision_calls = 2
        capture = next(stage for stage in sampler.middleware if isinstance(stage, run.CaptureContext))
        capture.records.append({"trial": 3, "context": {"additional": {"fixture_context_retained": True}}})
        driver.report.update(status="failed", failed_phase="selection", error_type="RuntimeError")
        driver.report["trials"] = [{"number": 3, "state": "FAIL"}]
        shared.write_report(driver.report, driver.destination)
        raise RuntimeError("provider echoed fixture-secret-never-in-errors")

    monkeypatch.setattr(run, "build_lm", lm_factory)
    monkeypatch.setattr(run, "build_decision_lm", lm_factory)
    monkeypatch.setattr(run.ExperimentDriver, "run", failed_selection)
    with pytest.raises(SystemExit) as stopped:
        run.cli()
    assert stopped.value.code == 1 and "RuntimeError" in caplog.text
    assert "fixture-secret-never-in-errors" not in caplog.text
    assert closed.count("task") == 1
    destination = output / "decision" / "boolq" / "decision-seed7.json"
    if phase == "selection":
        assert closed.count("selector") == 1
        report = json.loads(destination.read_text(encoding="utf-8"))
        assert report["status"] == "failed" and report["failed_phase"] == "selection"
        assert report["error_type"] == "RuntimeError"
        assert report["selector"]["decision_invocations"] == report["selector"]["logical_lm_calls"] == 2
        assert report["selector"]["failed_logical_lm_calls"] == 1
        assert report["selector"]["prompt_tokens_reported"] == 23
        assert report["selector"]["completion_tokens_reported"] == 29
        assert report["selector"]["estimated_cost_usd"] is None
        assert report["context_records"][0]["trial"] == 3
        assert report["context_records"][0]["context"]["additional"]["fixture_context_retained"] is True
    else:
        assert closed == ["task"] and not destination.exists()
    assert all(
        "fixture-secret-never-in-errors" not in path.read_text(encoding="utf-8") for path in output.rglob("*.json")
    )
    assert not (output / "comparison.csv").exists()
    assert not (output / ".run.lock").exists()
