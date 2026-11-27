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

from dspy_structure import DecisionSampler
from dspy_structure_cookbook import run as shared
from dspy_structure_cookbook_decision import provider, run


@pytest.fixture(autouse=True)
def no_unmocked_url_requests(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime tests must mock every direct URL request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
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


def install_native_providers(monkeypatch, latest_context):
    """Mock only HTTP bytes; preserve DSPy LM, adapters, callbacks and Choice."""
    requests = []

    def stream(self, request):
        payload = json.loads(request.body)
        semantic = request.url.startswith(provider.OPENROUTER_BASE)
        requests.append({"url": request.url, "payload": payload, "headers": dict(request.headers)})
        if semantic:
            context = latest_context()
            ids = context["candidate_ids"]
            chosen = "decomposed" if "decomposed" in ids else "supporting-quotes"
            content = {"selection": {"probabilities": {name: float(name == chosen) for name in ids}, "confidence": 1.0}}
            prompt_tokens, completion_tokens = 23, 29
        else:
            content = {"answer": "yes", "notes": "Fixture supporting passage evidence."}
            prompt_tokens, completion_tokens = 11, 13
        # JSONAdapter still expects JSON when a provider lacks response_format.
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
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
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
provider.dotenv_values = forbidden
run.load_key = forbidden
run.load_splits = forbidden
run.ollama_metadata = forbidden
run.model_catalog = forbidden
run.decision_lm = forbidden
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


def test_explicit_dotenv_overrides_process_key_without_interpolation_or_environment_mutation(tmp_path, monkeypatch):
    path = tmp_path / "selected.env"
    path.write_text('OPENAI_API_KEY=" fixture-file-${DO_NOT_EXPAND} "\n', encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-process-key")
    monkeypatch.setenv("DO_NOT_EXPAND", "must-not-appear")
    before = dict(os.environ)
    assert provider.load_key(path) == "fixture-file-${DO_NOT_EXPAND}"
    assert dict(os.environ) == before
    path.write_text("OPENAI_API_KEY=\n", encoding="utf-8")
    assert provider.load_key(path) == "fixture-process-key"
    assert dict(os.environ) == before
    assert provider.load_key(tmp_path / "absent.env") == "fixture-process-key"


@pytest.mark.parametrize("previous", [None, "", "http://previous-ollama.invalid:11499"])
@pytest.mark.parametrize("raise_inside", [False, True])
@pytest.mark.parametrize("key_present", [False, True])
@pytest.mark.parametrize("previous_mode", [None, "", "DEV"])
def test_native_ollama_capability_origin_uses_scoped_endpoint_and_restores_environment(
    monkeypatch, previous, raise_inside, key_present, previous_mode
):
    # Import the native lookup with its bundled cost map; no import-time catalog
    # download is needed to inspect this pure endpoint-selection method.
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    from litellm.llms.ollama.common_utils import OllamaModelInfo

    if previous is None:
        monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_API_BASE", previous)
    if key_present:
        monkeypatch.setenv("OPENAI_API_KEY", "fixture-openrouter-key-unchanged")
    else:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if previous_mode is None:
        monkeypatch.delenv("LITELLM_MODE", raising=False)
    else:
        monkeypatch.setenv("LITELLM_MODE", previous_mode)
    before = dict(os.environ)
    origin = "http://127.0.0.1:11435/"

    def scoped_lookup():
        with provider.ollama_capability_origin(origin):
            assert os.environ["OLLAMA_API_BASE"] == origin
            assert os.environ["LITELLM_MODE"] == "PRODUCTION"
            assert OllamaModelInfo.get_server_api_base() == "http://127.0.0.1:11435"
            assert OllamaModelInfo.get_server_api_base("http://explicit.invalid:11498/api/chat") == (
                "http://explicit.invalid:11498"
            )
            assert os.environ.get("OPENAI_API_KEY") == before.get("OPENAI_API_KEY")
            if raise_inside:
                raise RuntimeError("fixture request failure")

    if raise_inside:
        with pytest.raises(RuntimeError, match="fixture request failure"):
            scoped_lookup()
    else:
        scoped_lookup()
    assert dict(os.environ) == before


def test_first_native_litellm_import_uses_production_scope_without_loading_synthetic_dotenv(tmp_path):
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=synthetic-test-key-not-a-real-credential\nCOOKBOOK_IMPORT_MARKER=synthetic-dotenv-loaded\n",
        encoding="utf-8",
    )
    script = """
import json
import os
import socket
import sys
import urllib.request

def forbidden(*args, **kwargs):
    raise AssertionError("Native import/capability lookup must remain offline")

socket.socket.connect = forbidden
urllib.request.urlopen = forbidden
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'true'
from dspy_structure_cookbook_decision.provider import ollama_capability_origin
assert 'litellm' not in sys.modules
assert os.getenv('OPENAI_API_KEY') is None
assert os.getenv('COOKBOOK_IMPORT_MARKER') is None
before = {name: os.getenv(name) for name in ('OLLAMA_API_BASE', 'LITELLM_MODE', 'OPENAI_API_KEY')}
if sys.argv[1] == 'scoped':
    with ollama_capability_origin('http://127.0.0.1:11435'):
        from litellm.llms.ollama.common_utils import OllamaModelInfo
        assert OllamaModelInfo.get_server_api_base() == 'http://127.0.0.1:11435'
        assert os.getenv('LITELLM_MODE') == 'PRODUCTION'
        assert os.getenv('OPENAI_API_KEY') == before['OPENAI_API_KEY']
        assert os.getenv('COOKBOOK_IMPORT_MARKER') is None
    assert {name: os.getenv(name) for name in before} == before
    assert os.getenv('COOKBOOK_IMPORT_MARKER') is None
    print(json.dumps({'scoped_import_kept_credentials_explicit': True}))
else:
    # Sensitivity control: the same real import in a separate DEV process loads
    # this synthetic file, proving the scoped regression detects the actual bug.
    from litellm.llms.ollama.common_utils import OllamaModelInfo
    assert os.getenv('OPENAI_API_KEY') == 'synthetic-test-key-not-a-real-credential'
    assert os.getenv('COOKBOOK_IMPORT_MARKER') == 'synthetic-dotenv-loaded'
    print(json.dumps({'native_dev_control_loaded_synthetic_file': True}))
"""
    environment = dict(os.environ)
    for name in ("OPENAI_API_KEY", "OLLAMA_API_BASE", "LITELLM_MODE", "COOKBOOK_IMPORT_MARKER"):
        environment.pop(name, None)
    environment["LITELLM_LOCAL_MODEL_COST_MAP"] = "true"
    for mode, expected in (
        ("scoped", "scoped_import_kept_credentials_explicit"),
        ("native-dev-control", "native_dev_control_loaded_synthetic_file"),
    ):
        completed = subprocess.run(
            [sys.executable, "-c", script, mode],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert json.loads(completed.stdout) == {expected: True}


def test_missing_key_does_not_search_parent_dotenv_or_disclose_unrelated_values(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=parent-secret-must-not-be-read\n", encoding="utf-8")
    child = tmp_path / "child"
    child.mkdir()
    selected = child / "selected.env"
    selected.write_text("UNRELATED=private-unrelated-value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Set OPENAI_API_KEY") as error:
        provider.load_key(selected)
    assert "parent-secret" not in str(error.value)
    assert "private-unrelated-value" not in str(error.value)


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


def test_public_model_catalog_filters_unrelated_fields_and_rejects_missing_slug(monkeypatch):
    requests = []
    record = {
        "id": provider.DECISION_MODEL,
        "pricing": {"prompt": "0.000001"},
        "context_length": 1000,
        "supported_parameters": ["response_format"],
        "unrelated": "not-disclosed",
    }

    def response(url, *, timeout):
        requests.append((url, timeout))
        return io.BytesIO(json.dumps({"data": [record]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", response)
    selected = run.model_catalog(provider.DECISION_MODEL)
    assert set(selected) == {"id", "pricing", "context_length", "supported_parameters"}
    assert "not-disclosed" not in json.dumps(selected)
    assert requests == [("https://openrouter.ai/api/v1/models", 30)]
    with pytest.raises(ValueError, match="absent"):
        run.model_catalog("missing/fixture-model")


def test_native_openrouter_configuration_has_fixed_origin_and_separate_model_identity():
    counter = shared.CallCounter()
    lm = provider.decision_lm("fixture-router-key", callbacks=[counter])
    try:
        assert isinstance(lm, dspy.LM)
        assert lm.model == "openai/" + provider.DECISION_MODEL
        assert lm.model_type == "chat"
        assert lm.engine == "lm15"
        assert lm.cache is False
        assert lm.kwargs["api_base"] == "https://openrouter.ai/api/v1"
        assert lm.kwargs["api_key"] == "fixture-router-key"
        assert lm.kwargs["temperature"] == 0
        assert lm.kwargs["max_tokens"] == 384
        assert lm.kwargs["timeout"] == 90
        assert lm.callbacks == [counter]
    finally:
        lm.close()


@pytest.mark.parametrize(
    "policy,expected_type", [("random", optuna.samplers.RandomSampler), ("tpe", optuna.samplers.TPESampler)]
)
def test_raw_native_policies_do_not_require_selector_or_middleware(policy, expected_type):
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
    selector = provider.decision_lm("fixture-router-key", callbacks=[selector_counter])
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
    monkeypatch.setattr(shared, "load_splits", lambda name, **kwargs: (selection, heldout, provenance))
    try:
        with dspy.context(lm=task_lm, adapter=dspy.JSONAdapter()):
            report = shared.run_recipe(
                "boolq",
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
        for record in capture.records:
            context = record["context"]
            assert "task_brief" in context["extensions"]
            assert "program_descriptions" in context["extensions"]
            assert "factory_source" in context["extensions"]
            assert ("optuna_history" in context["extensions"]) is with_history
            assert "HELDOUT_" not in json.dumps(context)
            assert context["extensions"]["task_brief"]["dataset"]["selection_count"] == 2
            assert context["extensions"]["task_brief"]["objective"]["call_penalty"] == 0
            assert context["extensions"]["task_brief"]["selection_demonstrations"][0]["expected_answer"] == "yes"
        roots = [record["context"] for record in capture.records if record["context"]["parameter_id"] == "root"]
        if with_history:
            assert [len(context["extensions"]["optuna_history"]["trials"]) for context in roots] == [3, 4]
        child = capture.records[1]["context"]
        assert child["selections"] == {"root": "decomposed"}
        assert child["candidate_ids"] == ["supporting-quotes", "counter-evidence"]
        diagnostics = report["trials"][3]["semantic_decisions"]
        assert diagnostics["root"]["selected"] == "decomposed"
        assert diagnostics["root::decomposed.a:evidence"]["selected"] == "supporting-quotes"
        semantic_requests = [record for record in requests if record["url"].startswith(provider.OPENROUTER_BASE)]
        task_requests = [record for record in requests if not record["url"].startswith(provider.OPENROUTER_BASE)]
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
        assert sampler._session is None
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


def test_selector_usage_uses_actual_counter_and_history_deltas_not_task_model_costs():
    counter = shared.CallCounter()
    selector = provider.decision_lm("fixture-key")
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
            {"pricing": {"prompt": "0.002", "completion": "0.003"}},
            "fixture/router",
        )
        assert used["logical_lm_calls"] == 5 and used["failed_logical_lm_calls"] == 1
        assert used["decision_invocations"] == 3
        assert used["prompt_tokens_reported"] == 10 and used["completion_tokens_reported"] == 4
        assert used["successful_calls_with_usage"] == used["cache_or_unreported_usage_calls"] == 1
        assert used["estimated_cost_usd"] == pytest.approx(0.032)
        assert used["model"] == "fixture/router"
        assert "not an invoice" in used["cost_note"]
    finally:
        selector.close()


def test_cli_sanitizes_provider_exception_details(monkeypatch, capsys):
    def failure():
        raise RuntimeError("provider echoed fixture-private-key")

    monkeypatch.setattr(run, "main", failure)
    with pytest.raises(SystemExit) as stopped:
        run.cli()
    output = capsys.readouterr()
    assert stopped.value.code == 1
    assert "RuntimeError" in output.out
    assert "fixture-private-key" not in output.out + output.err


@pytest.mark.parametrize(
    "arguments,diagnostic",
    [
        (["--selection-size", "0"], "positive sample"),
        (["--test-size", "-1"], "positive sample"),
        (["--trials", "3"], "at least four trials"),
        (["--call-penalty", "nan"], "finite and nonnegative"),
        (["--call-penalty", "inf"], "finite and nonnegative"),
        (["--call-penalty", "-1"], "finite and nonnegative"),
        (["--policies", "decision", "decision"], "at most once"),
    ],
)
def test_live_cli_validates_bounds_before_credential_or_provider_reads(monkeypatch, capsys, arguments, diagnostic):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid CLI should stop before credentials or provider calls")

    monkeypatch.setattr(run, "load_key", forbidden)
    monkeypatch.setattr(run, "ollama_metadata", forbidden)
    monkeypatch.setattr(sys, "argv", ["decision", "--run", *arguments])
    with pytest.raises(SystemExit) as stopped:
        run.main()
    assert stopped.value.code == 2
    assert diagnostic in capsys.readouterr().err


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
    local_configs, local_lms = [], []

    def task_factory(model, **kwargs):
        local_configs.append((model, kwargs))
        # Preserve native LM/adapters/callbacks; mock this test's local transport
        # through LM15 so both providers share one inert HTTP-byte fixture.
        lm = local_native_lm(kwargs["callbacks"][0])
        local_lms.append(lm)
        return lm

    native_context = dspy.context
    monkeypatch.setattr(
        run,
        "dspy",
        SimpleNamespace(
            LM=task_factory,
            context=native_context,
            JSONAdapter=dspy.JSONAdapter,
            __version__=dspy.__version__,
            configure_cache=lambda **kwargs: dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True),
        ),
    )
    monkeypatch.setattr(run, "CaptureContext", ObservedCapture)
    monkeypatch.setattr(run, "verify_task_model", lambda origin: provider.HF_MODEL_SHA256)
    monkeypatch.setattr(run, "load_splits", lambda name, **kwargs: (selection, heldout, provenance))
    monkeypatch.setattr(shared, "load_splits", lambda name, **kwargs: (selection, heldout, provenance))
    monkeypatch.setattr(run, "verify_task_model", lambda origin: provider.HF_MODEL_SHA256)
    monkeypatch.setattr(
        run,
        "ollama_metadata",
        lambda base, model: {
            "origin": "http://127.0.0.1:11435",
            "model": {"digest": "fixture-local-digest", "details": {"quantization_level": "Q4_K_M"}},
        },
    )
    monkeypatch.setattr(
        run,
        "model_catalog",
        lambda model: {"id": model, "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    )
    monkeypatch.setattr(
        run, "importlib", SimpleNamespace(metadata=SimpleNamespace(version=lambda name: "fixture-version"))
    )
    env_file = tmp_path / "chosen.env"
    env_file.write_text("OPENAI_API_KEY=fixture-router-key\n", encoding="utf-8")
    output = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decision",
            "--run",
            "--env-file",
            str(env_file),
            "--selection-size",
            "2",
            "--test-size",
            "1",
            "--trials",
            "5",
            "--policies",
            "random",
            "decision",
            "decision-no-history",
            "--output",
            str(output),
        ],
    )
    run.main()
    assert len(local_configs) == len(local_lms) == 1
    model, config = local_configs[0]
    assert model == "ollama_chat/" + provider.TASK_MODEL
    assert config["api_key"] == "ollama" and config["api_base"] == "http://127.0.0.1:11435"
    assert config["engine"] == "litellm" and config["num_retries"] == 0
    assert config["max_tokens"] == 256 and config["num_ctx"] == 4096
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
            assert report["selector"]["estimated_cost_usd"] == pytest.approx(0.000324)
            assert len(report["context_records"]) == 4
            assert ("optuna_history" in report["context_records"][0]["context"]["extensions"]) is (policy == "decision")
    with (output / "comparison.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    assert all("fixture-router-key" not in path.read_text(encoding="utf-8") for path in output.rglob("*.json"))
    assert sum(record["url"].startswith(provider.OPENROUTER_BASE) for record in requests) == 8


@pytest.mark.parametrize("phase", ["selector-construction", "selection"])
def test_main_closes_models_and_retains_spent_selector_work_on_failure(tmp_path, monkeypatch, capsys, phase):
    selection, heldout, provenance = partitions()
    closed = []
    task = SimpleNamespace(history=[], close=lambda: closed.append("task"))
    monkeypatch.setattr(
        run,
        "dspy",
        SimpleNamespace(
            LM=lambda *args, **kwargs: task,
            context=dspy.context,
            JSONAdapter=dspy.JSONAdapter,
            __version__=dspy.__version__,
            configure_cache=lambda **kwargs: None,
        ),
    )
    monkeypatch.setattr(run, "load_splits", lambda name, **kwargs: (selection, heldout, provenance))
    monkeypatch.setattr(run, "verify_task_model", lambda origin: provider.HF_MODEL_SHA256)
    monkeypatch.setattr(
        run,
        "ollama_metadata",
        lambda *args: {
            "origin": "http://127.0.0.1:11435",
            "model": {"digest": "fixture-local-digest", "details": {"quantization_level": "Q4_K_M"}},
        },
    )
    monkeypatch.setattr(
        run,
        "model_catalog",
        lambda model: {
            "id": model,
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        },
    )
    monkeypatch.setattr(
        run, "importlib", SimpleNamespace(metadata=SimpleNamespace(version=lambda name: "fixture-version"))
    )
    env_file = tmp_path / "test-only.env"
    env_file.write_text("OPENAI_API_KEY=fixture-secret-never-in-errors\n", encoding="utf-8")
    output = tmp_path / "failure-reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decision",
            "--run",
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

    def selector_factory(key, **kwargs):
        if phase == "selector-construction":
            raise RuntimeError("provider echoed fixture-secret-never-in-errors")
        selector = provider.decision_lm(key, **kwargs)
        native_close = selector.close

        def close():
            closed.append("selector")
            native_close()

        selector.close = close
        return selector

    def failed_selection(name, **kwargs):
        sampler = kwargs["sampler"]
        selector = sampler.lm
        counter = selector.callbacks[0]
        counter.on_lm_start("successful", selector, {})
        counter.on_lm_end("successful", {}, None)
        selector.history.append({"usage": {"prompt_tokens": 23, "completion_tokens": 29}})
        counter.on_lm_start("failed", selector, {})
        counter.on_lm_end("failed", None, RuntimeError("fixture failure"))
        sampler.decision_calls = 2
        sampler.middleware[-1].records.append({"trial": 3, "context": {"fixture_context_retained": True}})
        shared.write_report(
            {"status": "selection_failed", "trials": [{"number": 3, "state": "FAIL"}]},
            kwargs["output"] / name / "decision-seed7.json",
        )
        raise RuntimeError("provider echoed fixture-secret-never-in-errors")

    monkeypatch.setattr(run, "decision_lm", selector_factory)
    monkeypatch.setattr(run, "run_recipe", failed_selection)
    with pytest.raises(SystemExit) as stopped:
        run.cli()
    terminal = capsys.readouterr()
    assert stopped.value.code == 1 and "RuntimeError" in terminal.out
    assert "fixture-secret-never-in-errors" not in terminal.out + terminal.err
    assert closed.count("task") == 1
    destination = output / "decision" / "boolq" / "decision-seed7.json"
    if phase == "selection":
        assert closed.count("selector") == 1
        report = json.loads(destination.read_text(encoding="utf-8"))
        assert report["status"] == "failed" and report["failed_phase"] == "selection_failed"
        assert report["error_type"] == "RuntimeError"
        assert report["selector"]["decision_invocations"] == report["selector"]["logical_lm_calls"] == 2
        assert report["selector"]["failed_logical_lm_calls"] == 1
        assert report["selector"]["prompt_tokens_reported"] == 23
        assert report["selector"]["completion_tokens_reported"] == 29
        assert report["selector"]["estimated_cost_usd"] == pytest.approx(0.000081)
        assert report["context_records"] == [{"trial": 3, "context": {"fixture_context_retained": True}}]
    else:
        assert closed == ["task"] and not destination.exists()
    assert all(
        "fixture-secret-never-in-errors" not in path.read_text(encoding="utf-8") for path in output.rglob("*.json")
    )
    assert not (output / "comparison.csv").exists()
