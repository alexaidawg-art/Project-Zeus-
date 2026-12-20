"""Offline tests for the OpenAI-compatible LLMProvider adapter."""

from __future__ import annotations

import io
import json
import urllib.error
from typing import Any

import pytest

from zeus.event_log import EventLog
from zeus.llm_interface import (
    LLMClient,
    LLMConfig,
    LLMConfigurationError,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from zeus.mock_provider import MockProvider
from zeus.openai_compatible_provider import (
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
    create_github_models_config,
    create_groq_config,
    create_ollama_config,
    create_openrouter_config,
    urllib_transport,
)

SECRET = "super-secret-test-key"


def make_config(**overrides: object) -> OpenAICompatibleConfig:
    values: dict[str, object] = {
        "base_url": "https://example.test/v1",
        "default_model": "demo-model",
        "provider_name": "openai-compatible",
        "api_key_env_var": "ZEUS_LLM_API_KEY",
        "allow_empty_api_key": False,
    }
    values.update(overrides)
    return OpenAICompatibleConfig(**values)  # type: ignore[arg-type]


def make_request(**overrides: object) -> LLMRequest:
    values: dict[str, object] = {
        "request_id": "req-001",
        "prompt": "Say hello",
        "model": "demo-model",
        "max_tokens": 32,
        "temperature": 0.0,
    }
    values.update(overrides)
    return LLMRequest(**values)  # type: ignore[arg-type]


def success_payload(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "demo-model",
        "choices": [
            {
                "message": {"content": "Hello from the adapter"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 4,
            "completion_tokens": 5,
            "total_tokens": 9,
        },
    }
    payload.update(overrides)
    return payload


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status
        self.closed = False

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        self.closed = True


class RecordingTransport:
    def __init__(self, result: object | None = None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[Any, float]] = []

    def __call__(self, request: Any, timeout: float) -> object:
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        if self.result is None:
            return json.dumps(success_payload()).encode("utf-8")
        return self.result


def make_provider(
    transport: RecordingTransport | None = None,
    *,
    config: OpenAICompatibleConfig | None = None,
    environ: dict[str, str] | None = None,
    timeout_seconds: float = 5.0,
) -> tuple[OpenAICompatibleProvider, RecordingTransport]:
    fake = transport or RecordingTransport()
    provider = OpenAICompatibleProvider(
        config or make_config(),
        transport=fake,
        timeout_seconds=timeout_seconds,
        environ={"ZEUS_LLM_API_KEY": SECRET} if environ is None else environ,
        clock=lambda: 1.0,
    )
    return provider, fake


def test_config_accepts_http_and_https_urls() -> None:
    https_config = make_config()
    http_config = make_config(
        base_url="http://127.0.0.1:11434/v1/",
        api_key_env_var=None,
        allow_empty_api_key=True,
        provider_name="ollama",
    )

    assert https_config.base_url == "https://example.test/v1"
    assert http_config.base_url == "http://127.0.0.1:11434/v1"
    assert http_config.allow_empty_api_key is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"base_url": "ftp://example.test"},
        {"base_url": "example.test"},
        {"base_url": "https://"},
        {"base_url": " "},
        {"default_model": ""},
        {"provider_name": " "},
        {"api_key_env_var": ""},
        {"allow_empty_api_key": "yes"},
        {"extra_headers": ["X-Test"]},
        {"extra_headers": {"": "x"}},
        {"extra_headers": {"X-Test": 1}},
        {"extra_headers": {"Authorization": "Bearer nope"}},
        {"api_key_env_var": None, "allow_empty_api_key": False},
    ],
)
def test_config_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(LLMConfigurationError):
        make_config(**overrides)


def test_config_accepts_optional_headers_and_explicit_empty_https_key() -> None:
    config = make_config(
        extra_headers=None,
        api_key_env_var=None,
        allow_empty_api_key=True,
    )
    headed = make_config(extra_headers={"X-Title": "zeus"})

    assert config.extra_headers == {}
    assert headed.extra_headers == {"X-Title": "zeus"}


def test_github_models_and_ollama_presets() -> None:
    github = create_github_models_config()
    ollama = create_ollama_config()
    groq = create_groq_config()
    openrouter = create_openrouter_config()

    assert github.base_url == "https://models.github.ai/inference"
    assert github.api_key_env_var == "GITHUB_TOKEN"
    assert github.default_model == "openai/gpt-4o-mini"
    assert github.allow_empty_api_key is False
    assert ollama.base_url == "http://127.0.0.1:11434/v1"
    assert ollama.allow_empty_api_key is True
    assert ollama.api_key_env_var is None
    assert groq.provider_name == "groq"
    assert openrouter.provider_name == "openrouter"


def test_is_available_requires_api_key_for_remote_endpoints() -> None:
    missing, _ = make_provider(environ={})
    present, _ = make_provider()
    ollama = OpenAICompatibleProvider(
        create_ollama_config(),
        transport=RecordingTransport(),
        environ={},
    )

    assert missing.is_available() is False
    assert present.is_available() is True
    assert ollama.is_available() is True


def test_generate_parses_chat_completions_and_token_usage() -> None:
    provider, transport = make_provider()

    response = provider.generate(make_request())

    assert response.text == "Hello from the adapter"
    assert response.usage.prompt_tokens == 4
    assert response.usage.completion_tokens == 5
    assert response.usage.total_tokens == 9
    assert response.provider_name == "openai-compatible"
    assert response.model == "demo-model"
    request, timeout = transport.calls[0]
    assert timeout == 5.0
    assert request.full_url == "https://example.test/v1/chat/completions"
    assert request.get_header("Authorization") == f"Bearer {SECRET}"
    body = json.loads(request.data.decode("utf-8"))
    assert body["messages"][0]["content"] == "Say hello"
    assert SECRET not in json.dumps(response.metadata)


def test_generate_accepts_readable_response_and_missing_total_tokens() -> None:
    payload = success_payload(
        usage={"prompt_tokens": 2, "completion_tokens": 3},
        choices=[{"message": {"content": "ok"}, "finish_reason": ""}],
        model="",
    )
    readable = FakeResponse(json.dumps(payload).encode("utf-8"))
    provider, _ = make_provider(RecordingTransport(result=readable))

    response = provider.generate(make_request())

    assert response.text == "ok"
    assert response.usage.total_tokens == 5
    assert response.finish_reason == "stop"
    assert readable.closed is True

    numeric_reason = success_payload(
        choices=[{"message": {"content": "ok"}, "finish_reason": 1}]
    )
    numeric_provider, _ = make_provider(
        RecordingTransport(result=json.dumps(numeric_reason).encode("utf-8"))
    )
    assert numeric_provider.generate(make_request()).finish_reason == "stop"


def test_generate_sends_extra_headers_without_requiring_a_key_for_ollama() -> None:
    transport = RecordingTransport()
    provider = OpenAICompatibleProvider(
        create_ollama_config(),
        transport=transport,
        environ={},
        clock=lambda: 2.0,
    )
    request = LLMRequest(
        request_id="req-ollama",
        prompt="Hello",
        model="llama3.2",
    )

    response = provider.generate(request)

    assert response.text == "Hello from the adapter"
    http_request, _timeout = transport.calls[0]
    assert http_request.get_header("Authorization") is None
    assert http_request.full_url.endswith("/chat/completions")


def test_timeout_http_connection_and_json_errors_are_mapped() -> None:
    timeout_provider, _ = make_provider(
        RecordingTransport(error=TimeoutError("slow"))
    )
    with pytest.raises(LLMTimeoutError, match="timed out"):
        timeout_provider.generate(make_request())

    http_timeout, _ = make_provider(
        RecordingTransport(
            error=urllib.error.HTTPError(
                "https://example.test/v1/chat/completions",
                504,
                "gateway timeout",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )
        )
    )
    with pytest.raises(LLMTimeoutError):
        http_timeout.generate(make_request())

    http_error, _ = make_provider(
        RecordingTransport(
            error=urllib.error.HTTPError(
                "https://example.test/v1/chat/completions",
                503,
                f"unavailable {SECRET}",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )
        )
    )
    with pytest.raises(LLMProviderUnavailableError, match="HTTP 503") as unavailable:
        http_error.generate(make_request())
    assert SECRET not in str(unavailable.value)

    url_timeout, _ = make_provider(
        RecordingTransport(error=urllib.error.URLError(TimeoutError("timed out")))
    )
    with pytest.raises(LLMTimeoutError):
        url_timeout.generate(make_request())

    url_error, _ = make_provider(
        RecordingTransport(error=urllib.error.URLError("connection refused"))
    )
    with pytest.raises(LLMProviderUnavailableError, match="connection failed"):
        url_error.generate(make_request())

    os_error, _ = make_provider(RecordingTransport(error=OSError("down")))
    with pytest.raises(LLMProviderUnavailableError, match="OSError"):
        os_error.generate(make_request())

    generic, _ = make_provider(RecordingTransport(error=RuntimeError(SECRET)))
    with pytest.raises(LLMProviderUnavailableError) as generic_error:
        generic.generate(make_request())
    assert SECRET not in str(generic_error.value)

    malformed, _ = make_provider(RecordingTransport(result=b"not-json"))
    with pytest.raises(LLMResponseFormatError, match="JSON"):
        malformed.generate(make_request())


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff\xfe",
        json.dumps(["not", "an", "object"]).encode("utf-8"),
        json.dumps({"choices": []}).encode("utf-8"),
        json.dumps({"choices": ["bad"]}).encode("utf-8"),
        json.dumps({"choices": [{}]}).encode("utf-8"),
        json.dumps({"choices": [{"message": {"content": 12}}]}).encode("utf-8"),
        json.dumps(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": "x", "completion_tokens": 1},
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": True},
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 9,
                },
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": "3",
                },
            }
        ).encode("utf-8"),
        json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"),
    ],
)
def test_malformed_success_payloads_raise_format_errors(payload: bytes) -> None:
    provider, _ = make_provider(RecordingTransport(result=payload))

    with pytest.raises(LLMResponseFormatError):
        provider.generate(make_request())


def test_transport_contract_and_http_status_failures() -> None:
    bad_type, _ = make_provider(RecordingTransport(result=object()))
    with pytest.raises(LLMResponseFormatError, match="bytes"):
        bad_type.generate(make_request())

    class TextBody:
        def read(self) -> str:
            return "nope"

    text_body, _ = make_provider(RecordingTransport(result=TextBody()))
    with pytest.raises(LLMResponseFormatError, match="bytes"):
        text_body.generate(make_request())

    status_error, _ = make_provider(
        RecordingTransport(result=FakeResponse(b"{}", status=500))
    )
    with pytest.raises(LLMProviderUnavailableError, match="HTTP 500"):
        status_error.generate(make_request())


def test_secret_redaction_covers_authorization_and_api_keys() -> None:
    leaked = (
        f"Authorization: Bearer {SECRET} failed for api key {SECRET}"
    )
    provider, _ = make_provider(
        RecordingTransport(error=urllib.error.URLError(leaked))
    )

    with pytest.raises(LLMProviderUnavailableError) as error:
        provider.generate(make_request())

    message = str(error.value)
    assert SECRET not in message
    assert "Bearer [REDACTED]" in message or "[REDACTED]" in message
    assert "Authorization" not in message or "[REDACTED]" in message


def test_missing_key_and_invalid_constructor_values() -> None:
    provider, _ = make_provider(environ={})
    with pytest.raises(LLMConfigurationError, match="API key"):
        provider.generate(make_request())

    with pytest.raises(TypeError, match="LLMRequest"):
        make_provider()[0].generate("prompt")  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="OpenAICompatibleConfig"):
        OpenAICompatibleProvider("config")  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="transport"):
        OpenAICompatibleProvider(make_config(), transport="nope")  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="timeout_seconds"):
        OpenAICompatibleProvider(make_config(), timeout_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="timeout_seconds"):
        OpenAICompatibleProvider(make_config(), timeout_seconds=0)
    with pytest.raises(LLMConfigurationError, match="clock"):
        OpenAICompatibleProvider(make_config(), clock="clock")  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="environ"):
        OpenAICompatibleProvider(make_config(), environ=["x"])  # type: ignore[arg-type]


def test_invalid_clock_and_non_string_environ_values() -> None:
    provider = OpenAICompatibleProvider(
        make_config(),
        transport=RecordingTransport(),
        environ={"ZEUS_LLM_API_KEY": SECRET},
        clock=lambda: True,  # type: ignore[return-value, arg-type]
    )
    with pytest.raises(LLMConfigurationError, match="clock"):
        provider.generate(make_request())

    empty_key = OpenAICompatibleProvider(
        make_config(),
        transport=RecordingTransport(),
        environ={"ZEUS_LLM_API_KEY": 12},  # type: ignore[dict-item]
    )
    assert empty_key.is_available() is False


def test_runtime_swapping_with_mock_provider_inside_llm_client() -> None:
    event_log = EventLog()
    adapter, _ = make_provider()
    mock = MockProvider("mock", responses="from-mock")
    client = LLMClient(
        LLMConfig(
            provider_name="openai-compatible",
            model_name="demo-model",
            max_tokens=32,
            temperature=0.0,
        ),
        provider=adapter,
        event_log=event_log,
    )
    client.register_provider(mock)

    adapter_response = client.generate(make_request())
    client.switch_provider("mock")
    mock_response = client.generate(
        make_request(request_id="req-002", prompt="Say hello again")
    )

    assert adapter_response.text == "Hello from the adapter"
    assert mock_response.text == "from-mock"
    assert mock_response.provider_name == "mock"
    serialized = json.dumps(
        [event.payload for event in event_log.get_events()]
    )
    assert SECRET not in serialized


def test_default_transport_symbol_is_stdlib_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request: object, timeout: float) -> bytes:
        captured["request"] = request
        captured["timeout"] = timeout
        return b"{}"

    monkeypatch.setattr(
        "zeus.openai_compatible_provider.urllib.request.urlopen",
        fake_urlopen,
    )
    request = object()
    assert urllib_transport(request, 1.5) == b"{}"  # type: ignore[arg-type]
    assert captured["timeout"] == 1.5
    provider = OpenAICompatibleProvider(
        create_ollama_config(),
        environ={},
    )
    assert provider.is_available() is True
    assert provider.config.provider_name == "ollama"


def test_provider_reraises_typed_transport_errors() -> None:
    typed, _ = make_provider(
        RecordingTransport(error=LLMResponseFormatError("already typed"))
    )
    with pytest.raises(LLMResponseFormatError, match="already typed"):
        typed.generate(make_request())

    unavailable, _ = make_provider(
        RecordingTransport(error=LLMProviderUnavailableError("down"))
    )
    with pytest.raises(LLMProviderUnavailableError, match="down"):
        unavailable.generate(make_request())

    timeout, _ = make_provider(
        RecordingTransport(error=LLMTimeoutError("late"))
    )
    with pytest.raises(LLMTimeoutError, match="late"):
        timeout.generate(make_request())

    config_error, _ = make_provider(
        RecordingTransport(error=LLMConfigurationError("bad"))
    )
    with pytest.raises(LLMConfigurationError, match="bad"):
        config_error.generate(make_request())


def test_url_error_without_reason_and_github_preset_header() -> None:
    provider, _ = make_provider(
        RecordingTransport(error=urllib.error.URLError(None))  # type: ignore[arg-type]
    )
    with pytest.raises(LLMProviderUnavailableError, match="unavailable"):
        provider.generate(make_request())

    transport = RecordingTransport()
    github = OpenAICompatibleProvider(
        create_github_models_config(),
        transport=transport,
        environ={"GITHUB_TOKEN": SECRET},
        clock=lambda: 1.0,
    )
    response = github.generate(
        LLMRequest(
            request_id="req-gh",
            prompt="Hello",
            model="openai/gpt-4o-mini",
        )
    )
    assert response.provider_name == "github-models"
    assert transport.calls[0][0].full_url == (
        "https://models.github.ai/inference/chat/completions"
    )
