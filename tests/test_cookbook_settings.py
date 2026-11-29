"""Pinned Pydantic CLI settings and native generic endpoint configuration boundaries."""

import json
import os
from typing import ClassVar

import dspy
import pytest
from dspy._vendor.lm15.transports import StdlibTransport, TransportResponse
from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import CliApp

from dspy_structure_cookbook import settings as configuration
from dspy_structure_cookbook.settings import LMSettings, RecipeSettings, build_lm, resolve_credentials


class CaptureSettings(RecipeSettings):
    """Exercise CliApp without building a recipe or starting any provider client."""

    invocations: ClassVar[list] = []

    def cli_cmd(self):
        self.invocations.append(self)


class SeparateModels(CaptureSettings):
    """Application-owned defaults remain intact under native nested partial updates."""

    task: LMSettings = Field(default=LMSettings(model="task-model", base_url="https://task.example/v1", max_tokens=123))
    decision: LMSettings = Field(
        default=LMSettings(
            model="decision-model", base_url="https://decision.example/v1", max_tokens=321, cache=False, seed=None
        )
    )


def test_native_cliapp_parses_nested_explicit_settings_and_runs_the_typed_command():
    command = CliApp.run(
        CaptureSettings,
        cli_args=[
            "--task.model",
            "vendor/model",
            "--task.base-url",
            "https://compatible.example/api/v1/",
            "--task.max-tokens",
            "87",
            "--task.temperature",
            "0.4",
            "--selection-size",
            "2",
            "--test-size",
            "3",
            "--trials",
            "4",
            "--sampler",
            "random",
            "--call-penalty",
            "0.1",
        ],
    )
    assert CaptureSettings.invocations[-1] is command
    assert isinstance(command.task, LMSettings)
    assert command.task.model == "vendor/model"
    assert command.task.base_url == "https://compatible.example/api/v1"
    assert command.task.max_tokens == 87
    assert command.task.temperature == 0.4
    assert (command.selection_size, command.test_size, command.trials, command.sampler) == (2, 3, 4, "random")
    assert command.call_penalty == 0.1
    assert command.run is False


@pytest.mark.parametrize(
    "options",
    [
        {"model": ""},
        {"model": "   "},
        {"model": " leading-space"},
        {"api_key_env": ""},
        {"api_key_env": " key "},
        {"api_key": " \t "},
        {"base_url": "localhost:8000/v1"},
        {"base_url": "file:///tmp/provider"},
        {"base_url": "ftp://provider.example"},
        {"base_url": "https:///missing-host"},
        {"base_url": "https://user:secret@provider.example/v1"},
        {"base_url": "https://provider.example/v1?api_key=secret"},
        {"base_url": "https://provider.example/v1#fragment"},
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"max_tokens": 0},
        {"num_retries": -1},
        {"unknown_generation_option": "unsupported"},
    ],
)
def test_language_model_settings_reject_invalid_or_undetermined_configuration(options):
    with pytest.raises(ValidationError):
        LMSettings(**options)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--selection-size", "0"],
        ["--test-size", "-2"],
        ["--trials", "2"],
        ["--call-penalty", "-1"],
        ["--call-penalty", "nan"],
        ["--call-penalty", "inf"],
        ["--task.max-tokens", "0"],
    ],
)
def test_pydantic_cli_validation_rejects_invalid_execution_bounds_before_cli_cmd(arguments):
    previous = len(CaptureSettings.invocations)
    with pytest.raises(ValidationError):
        CliApp.run(CaptureSettings, cli_args=arguments)
    assert len(CaptureSettings.invocations) == previous


def test_native_cli_rejects_unknown_flags_instead_of_custom_parsing_or_silent_acceptance(capsys):
    with pytest.raises(SystemExit) as error:
        CliApp.run(CaptureSettings, cli_args=["--unknown-provider-flag", "anything"])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_cli_init_opted_environment_dotenv_and_defaults_follow_documented_precedence(tmp_path, monkeypatch):
    selected = tmp_path / "selected.env"
    selected.write_text(
        "DSPY_COOKBOOK_TASK__MODEL=file-model\n"
        "DSPY_COOKBOOK_TASK__MAX_TOKENS=91\n"
        "DSPY_COOKBOOK_TASK__TEMPERATURE=0.2\n"
        "DSPY_COOKBOOK_TASK__TIMEOUT=22\n"
        "DSPY_COOKBOOK_SELECTION_SIZE=5\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__MODEL", "environment-model")
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__MAX_TOKENS", "92")
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__TEMPERATURE", "0.3")
    command = CliApp.run(
        CaptureSettings,
        cli_args=["--run", "--use-env", "--env-file", str(selected), "--task.model", "cli-model"],
        task={"model": "constructor-model", "max_tokens": 93},
    )
    assert command.task.model == "cli-model"
    assert command.task.max_tokens == 93
    assert command.task.temperature == 0.3
    assert command.task.timeout == 22
    assert command.selection_size == 5
    assert command.task.num_retries == 0
    assert command.output == RecipeSettings().output


def test_environment_and_dotenv_cannot_authorize_execution_or_enable_themselves(tmp_path, monkeypatch):
    selected = tmp_path / "unselected.env"
    selected.write_text("DSPY_COOKBOOK_RUN=true\nDSPY_COOKBOOK_TASK__MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setenv("DSPY_COOKBOOK_RUN", "true")
    monkeypatch.setenv("DSPY_COOKBOOK_USE_ENV", "true")
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__MODEL", "environment-model")
    command = CliApp.run(CaptureSettings, cli_args=["--env-file", str(selected), "--use-env"])
    assert command.run is False
    assert command.task.model == LMSettings().model
    command = CliApp.run(CaptureSettings, cli_args=["--run", "--env-file", str(selected)])
    assert command.use_env is False
    assert command.task.model == "file-model"


def test_explicit_cli_environment_toggle_overrides_constructor_and_environment_source(monkeypatch):
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__MODEL", "environment-model")
    monkeypatch.setenv("DSPY_COOKBOOK_USE_ENV", "false")
    disabled = CliApp.run(CaptureSettings, cli_args=["--run", "--no-use-env"], use_env=True)
    assert disabled.use_env is False
    assert disabled.task.model == LMSettings().model
    enabled = CliApp.run(CaptureSettings, cli_args=["--run", "--use-env"], use_env=False)
    assert enabled.use_env is True
    assert enabled.task.model == "environment-model"


@pytest.mark.parametrize(
    "arguments", [[], ["--use-env"], ["--list"], ["--help"], ["--run", "--list"], ["--run", "--list", "--use-env"]]
)
def test_inspection_help_and_list_do_not_read_even_explicit_external_config(arguments, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline settings must not read dotenv")

    monkeypatch.setattr(configuration, "dotenv_values", forbidden)
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__MODEL", "environment-model")
    argv = [*arguments, "--env-file", str(tmp_path / "not-present.env")]
    if "--help" in arguments:
        with pytest.raises(SystemExit) as error:
            CliApp.run(CaptureSettings, cli_args=argv)
        assert error.value.code == 0
    else:
        command = CliApp.run(CaptureSettings, cli_args=argv)
        assert command.task.model == LMSettings().model
        assert resolve_credentials(command) is command


def test_explicit_missing_dotenv_fails_only_after_execution_opt_in(tmp_path):
    with pytest.raises(ValueError, match="explicitly selected env_file does not exist"):
        CliApp.run(CaptureSettings, cli_args=["--run", "--env-file", str(tmp_path / "missing.env")])


def test_selected_dotenv_does_not_interpolate_other_environment_variables(tmp_path, monkeypatch):
    selected = tmp_path / "selected.env"
    selected.write_text(
        "DSPY_COOKBOOK_TASK__MODEL=${SHOULD_NOT_EXPAND}\nTASK_KEY=${SHOULD_NOT_EXPAND}\n", encoding="utf-8"
    )
    monkeypatch.setenv("SHOULD_NOT_EXPAND", "private-environment-value")
    command = CliApp.run(
        CaptureSettings,
        cli_args=["--run", "--env-file", str(selected), "--task.api-key-env", "TASK_KEY"],
    )
    assert command.task.model == "${SHOULD_NOT_EXPAND}"
    resolved = resolve_credentials(command)
    assert resolved.task.api_key.get_secret_value() == "${SHOULD_NOT_EXPAND}"


def test_nested_cli_and_external_partial_updates_keep_recipe_defaults_and_instances_isolated(tmp_path, monkeypatch):
    selected = tmp_path / "selected.env"
    selected.write_text("DSPY_COOKBOOK_DECISION__TEMPERATURE=0.6\n", encoding="utf-8")
    monkeypatch.setenv("DSPY_COOKBOOK_TASK__TIMEOUT", "17")
    command = CliApp.run(
        SeparateModels,
        cli_args=["--run", "--use-env", "--env-file", str(selected), "--task.temperature", "0.4"],
    )
    assert command.task.model == "task-model"
    assert command.task.base_url == "https://task.example/v1"
    assert command.task.max_tokens == 123
    assert command.task.timeout == 17
    assert command.task.temperature == 0.4
    assert command.decision.model == "decision-model"
    assert command.decision.base_url == "https://decision.example/v1"
    assert command.decision.max_tokens == 321
    assert command.decision.temperature == 0.6
    assert command.decision.cache is False
    assert command.decision.seed is None
    fresh = SeparateModels()
    command.task.model = "changed-instance"
    assert fresh.task.model == "task-model"
    assert command.task is not fresh.task
    assert command.decision is not fresh.decision


def test_explicit_task_and_selector_named_credentials_are_isolated_with_environment_over_dotenv(tmp_path, monkeypatch):
    selected = tmp_path / "selected.env"
    selected.write_text("TASK_CREDENTIAL=file-task\nSELECTOR_CREDENTIAL=file-selector\n", encoding="utf-8")
    monkeypatch.setenv("TASK_CREDENTIAL", "environment-task")
    monkeypatch.setenv("OPENAI_API_KEY", "unselected-ambient-key")
    command = SeparateModels(
        run=True,
        use_env=True,
        env_file=selected,
        task={"api_key_env": "TASK_CREDENTIAL"},
        decision={"api_key_env": "SELECTOR_CREDENTIAL"},
    )
    environment = dict(os.environ)
    resolved = resolve_credentials(command)
    assert resolved.task.api_key.get_secret_value() == "environment-task"
    assert resolved.decision.api_key.get_secret_value() == "file-selector"
    assert command.task.api_key is None
    assert command.decision.api_key is None
    assert dict(os.environ) == environment
    explicit = SeparateModels(
        run=True,
        task={"api_key": SecretStr("explicit-task"), "api_key_env": "ABSENT_TASK_KEY"},
        decision={"api_key": SecretStr("explicit-selector"), "api_key_env": "ABSENT_SELECTOR_KEY"},
    )
    resolved_explicit = resolve_credentials(explicit)
    assert resolved_explicit.task.api_key.get_secret_value() == "explicit-task"
    assert resolved_explicit.decision.api_key.get_secret_value() == "explicit-selector"


@pytest.mark.parametrize("name", ["task", "decision"])
def test_missing_selected_credential_has_actionable_secret_free_failure(name, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-an-implicit-fallback")
    command = SeparateModels(run=True, **{name: {"api_key_env": "EXPLICIT_ABSENT_KEY"}})
    with pytest.raises(ValueError, match=f"Missing explicitly selected {name} credential") as error:
        resolve_credentials(command)
    assert "must-not-be-an-implicit-fallback" not in str(error.value)


def test_empty_named_credentials_are_rejected_and_process_keys_require_opt_in(monkeypatch):
    monkeypatch.setenv("NAMED_KEY", "   ")
    command = CaptureSettings(run=True, use_env=True, task={"api_key_env": "NAMED_KEY"})
    with pytest.raises(ValueError, match="Missing explicitly selected task credential"):
        resolve_credentials(command)
    monkeypatch.setenv("NAMED_KEY", "available-but-not-opted-in")
    with pytest.raises(ValueError, match="Missing explicitly selected task credential"):
        resolve_credentials(command.model_copy(update={"use_env": False}))


def test_credentials_never_appear_in_repr_dump_help_or_public_metadata(capsys):
    secret = "recognizable-test-credential"

    class SecretDefaults(CaptureSettings):
        task: LMSettings = Field(default=LMSettings(api_key=SecretStr(secret)))

    command = SecretDefaults()
    assert secret not in repr(command)
    assert secret not in command.model_dump_json()
    assert "api_key" not in command.task.model_dump()
    public = command.task.public_metadata()
    assert secret not in json.dumps(public)
    assert "api_key" not in public["generation"]
    assert "unverified" in public["identity_note"]
    another_key = command.task.model_copy(update={"api_key": SecretStr("different-credential")})
    assert public == another_key.public_metadata()
    with pytest.raises(SystemExit) as error:
        CliApp.run(SecretDefaults, cli_args=["--help"])
    assert error.value.code == 0
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    with pytest.raises(ValidationError) as error:
        LMSettings(api_key="   ")
    assert "input_value" not in str(error.value)


@pytest.mark.parametrize("key", [None, "selected-test-key"])
def test_native_generic_endpoint_uses_explicit_model_generation_and_no_ambient_key(key, monkeypatch):
    requests = []
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key-never-forwarded")

    def stream(self, request):
        requests.append(request)
        body = {
            "id": "offline-settings-response",
            "model": "vendor/served-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "configured endpoint"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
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
    configured = LMSettings(
        model="vendor/served-model",
        base_url="https://compatible.example/serving/v1/",
        api_key=SecretStr(key) if key else None,
        temperature=0.25,
        max_tokens=37,
        seed=12,
        timeout=14,
        cache=False,
    )
    lm = build_lm(configured)
    try:
        assert isinstance(lm, dspy.LM)
        assert lm.model == "openai/vendor/served-model"
        assert lm("Fixture request") == ["configured endpoint"]
        assert len(requests) == 1
        request = requests[0]
        assert request.url == "https://compatible.example/serving/v1/chat/completions"
        payload = json.loads(request.body)
        assert payload["model"] == "vendor/served-model"
        assert payload["temperature"] == 0.25
        assert payload["max_completion_tokens"] == 37
        assert payload["seed"] == 12
        authorization = next(value for name, value in request.headers if name.casefold() == "authorization")
        assert authorization == "Bearer " + (key or "cookbook-no-key")
        assert "ambient-key-never-forwarded" not in repr(request.headers)
    finally:
        lm.close()


def test_native_lm_omits_unspecified_seed_and_preserves_callbacks():
    callback = dspy.utils.callback.BaseCallback()
    lm = build_lm(LMSettings(seed=None, temperature=None), callbacks=[callback])
    try:
        assert "seed" not in lm.kwargs
        assert lm.kwargs["temperature"] is None
        assert lm.callbacks == [callback]
    finally:
        lm.close()
