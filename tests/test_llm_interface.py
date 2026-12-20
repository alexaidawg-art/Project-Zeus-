"""Tests for the provider-independent LLM interface and client facade."""

import math

import pytest

from zeus.event_log import EventLog
from zeus.llm_interface import (
    LLM_PROVIDER_REGISTERED,
    LLM_PROVIDER_SWITCHED,
    LLM_REQUEST_COMPLETED,
    LLM_REQUEST_FAILED,
    LLM_REQUEST_STARTED,
    LLMClient,
    LLMConfig,
    LLMConfigurationError,
    LLMError,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMTimeoutError,
    TokenUsage,
    parse_json_value,
    record_llm_event,
    require_event_log,
)
from zeus.mock_provider import ManualClock, MockProvider


def make_config(**overrides: object) -> LLMConfig:
    values: dict[str, object] = {
        "provider_name": "mock",
        "model_name": "mock-model",
        "max_tokens": 32,
        "temperature": 0.2,
        "timeout_seconds": 5.0,
        "max_prompt_chars": 64,
        "max_response_chars": 128,
    }
    values.update(overrides)
    return LLMConfig(**values)  # type: ignore[arg-type]


def make_request(**overrides: object) -> LLMRequest:
    values: dict[str, object] = {
        "request_id": "req-001",
        "prompt": "Propose a node",
        "model": "mock-model",
    }
    values.update(overrides)
    return LLMRequest(**values)  # type: ignore[arg-type]


def make_usage() -> TokenUsage:
    return TokenUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5)


def make_response(**overrides: object) -> LLMResponse:
    values: dict[str, object] = {
        "request_id": "req-001",
        "provider_name": "mock",
        "model": "mock-model",
        "text": '{"operation": "create_node"}',
        "usage": make_usage(),
        "latency_seconds": 0.1,
    }
    values.update(overrides)
    return LLMResponse(**values)  # type: ignore[arg-type]


class StubProvider:
    """Minimal adapter used to inject malformed or failing responses."""

    def __init__(
        self,
        provider_name: str = "mock",
        *,
        available: bool = True,
        response: object | None = None,
        error: BaseException | None = None,
    ) -> None:
        self._provider_name = provider_name
        self._available = available
        self._response = response
        self._error = error

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def is_available(self) -> bool:
        return self._available

    def generate(self, request: LLMRequest) -> LLMResponse:
        if self._error is not None:
            raise self._error
        if self._response is None:
            return make_response(request_id=request.request_id)
        return self._response  # type: ignore[return-value]


def test_token_usage_accepts_consistent_counts() -> None:
    usage = make_usage()

    assert usage.prompt_tokens == 2
    assert usage.completion_tokens == 3
    assert usage.total_tokens == 5


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prompt_tokens", True),
        ("completion_tokens", 1.5),
        ("total_tokens", "5"),
    ],
)
def test_token_usage_rejects_invalid_types(field: str, value: object) -> None:
    values = {
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
        field: value,
    }

    with pytest.raises(TypeError):
        TokenUsage(**values)  # type: ignore[arg-type]


def test_token_usage_rejects_negative_counts() -> None:
    with pytest.raises(ValueError, match="prompt_tokens"):
        TokenUsage(prompt_tokens=-1, completion_tokens=0, total_tokens=-1)


def test_token_usage_rejects_inconsistent_total() -> None:
    with pytest.raises(ValueError, match="total_tokens"):
        TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=3)


def test_llm_config_accepts_bounded_values() -> None:
    config = make_config()

    assert config.provider_name == "mock"
    assert config.model_name == "mock-model"
    assert config.max_tokens == 32


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider_name": ""},
        {"model_name": " "},
        {"max_tokens": 0},
        {"max_tokens": 4097},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": math.inf},
        {"timeout_seconds": 0},
        {"timeout_seconds": 121},
        {"max_prompt_chars": 0},
        {"max_prompt_chars": 32_001},
        {"max_response_chars": 0},
        {"max_response_chars": 32_001},
    ],
)
def test_llm_config_rejects_invalid_or_unbounded_values(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(LLMConfigurationError):
        make_config(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_tokens": True},
        {"temperature": True},
        {"timeout_seconds": "5"},
        {"max_prompt_chars": 8.5},
    ],
)
def test_llm_config_rejects_invalid_types(overrides: dict[str, object]) -> None:
    with pytest.raises(LLMConfigurationError):
        make_config(**overrides)


def test_llm_request_copies_metadata_and_schema() -> None:
    metadata = {"task_id": "task-001"}
    schema = {"type": "object", "required": ["operation"]}
    request = make_request(metadata=metadata, expected_schema=schema)
    metadata["task_id"] = "changed"
    schema["type"] = "array"

    assert request.metadata == {"task_id": "task-001"}
    assert request.expected_schema == {
        "type": "object",
        "required": ["operation"],
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"request_id": ""},
        {"prompt": " "},
        {"model": ""},
        {"max_tokens": 0},
        {"temperature": 3.0},
    ],
)
def test_llm_request_rejects_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        make_request(**overrides)


def test_llm_request_rejects_invalid_flags_and_containers() -> None:
    with pytest.raises(TypeError, match="expected_json"):
        make_request(expected_json="yes")
    with pytest.raises(TypeError, match="expected_schema"):
        make_request(expected_schema=["operation"])
    with pytest.raises(TypeError, match="metadata"):
        make_request(metadata=["task"])
    with pytest.raises(TypeError, match="max_tokens"):
        make_request(max_tokens=True)
    with pytest.raises(TypeError, match="temperature"):
        make_request(temperature=False)


def test_llm_response_copies_metadata() -> None:
    metadata = {"offline": True}
    response = make_response(metadata=metadata)
    metadata["offline"] = False

    assert response.metadata == {"offline": True}
    assert response.finish_reason == "stop"


def test_llm_response_rejects_invalid_fields() -> None:
    with pytest.raises(ValueError, match="request_id"):
        make_response(request_id="")
    with pytest.raises(TypeError, match="text"):
        make_response(text=123)
    with pytest.raises(TypeError, match="usage"):
        make_response(usage={"prompt_tokens": 1})
    with pytest.raises(ValueError, match="latency_seconds"):
        make_response(latency_seconds=-0.1)
    with pytest.raises(ValueError, match="finish_reason"):
        make_response(finish_reason=" ")
    with pytest.raises(TypeError, match="metadata"):
        make_response(metadata=["x"])


def test_parse_json_value_accepts_object() -> None:
    assert parse_json_value('{"operation": "create_node"}') == {
        "operation": "create_node"
    }


@pytest.mark.parametrize("text", ["", "   ", "not-json", "{", '{"a": NaN}'])
def test_parse_json_value_rejects_invalid_text(text: str) -> None:
    with pytest.raises(LLMResponseFormatError):
        parse_json_value(text)


def test_require_event_log_rejects_invalid_value() -> None:
    with pytest.raises(TypeError, match="event_log"):
        require_event_log("log")  # type: ignore[arg-type]


def test_record_llm_event_is_optional() -> None:
    record_llm_event(None, LLM_REQUEST_STARTED, {"request_id": "req-001"})
    log = EventLog()
    record_llm_event(log, LLM_REQUEST_STARTED, {"request_id": "req-001"})

    assert log.event_count() == 1
    assert log.get_events()[0].payload["request_id"] == "req-001"


def test_client_registers_initial_provider_and_generates() -> None:
    clock = ManualClock()
    provider = MockProvider(
        responses='{"ok": true}',
        clock=clock,
        latency_seconds=0.25,
    )
    log = EventLog()
    client = LLMClient(make_config(), provider=provider, event_log=log, clock=clock)

    response = client.generate(make_request())

    assert response.text == '{"ok": true}'
    assert response.provider_name == "mock"
    assert client.active_provider_name == "mock"
    assert client.registered_providers() == ("mock",)
    assert [event.event_type for event in log.get_events()] == [
        LLM_PROVIDER_REGISTERED,
        LLM_REQUEST_STARTED,
        LLM_REQUEST_COMPLETED,
    ]


def test_client_complete_builds_request_from_config() -> None:
    provider = MockProvider(responses="plain text")
    client = LLMClient(make_config(), provider=provider)

    response = client.complete("Summarize the graph", "req-complete")

    assert response.request_id == "req-complete"
    assert provider.last_request() is not None
    assert provider.last_request().prompt == "Summarize the graph"
    assert provider.last_request().max_tokens == 32


def test_client_switches_providers_at_runtime() -> None:
    first = MockProvider("mock", responses="from-a")
    second = MockProvider("mock-b", responses="from-b")
    log = EventLog()
    client = LLMClient(make_config(), provider=first, event_log=log)
    client.register_provider(second)

    assert client.generate(make_request()).text == "from-a"
    client.switch_provider("mock-b")
    switched = client.generate(make_request(request_id="req-002"))

    assert switched.text == "from-b"
    assert switched.provider_name == "mock-b"
    assert client.get_provider("mock").provider_name == "mock"
    assert LLM_PROVIDER_SWITCHED in [
        event.event_type for event in log.get_events()
    ]


def test_client_rejects_invalid_construction() -> None:
    with pytest.raises(LLMConfigurationError, match="LLMConfig"):
        LLMClient("config")  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="clock"):
        LLMClient(make_config(), clock="clock")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="event_log"):
        LLMClient(make_config(), event_log="log")  # type: ignore[arg-type]


def test_client_rejects_mismatched_initial_provider() -> None:
    provider = MockProvider("other")

    with pytest.raises(LLMConfigurationError, match="provider_name"):
        LLMClient(make_config(), provider=provider)


def test_client_rejects_invalid_registration_and_switching() -> None:
    client = LLMClient(make_config(), provider=MockProvider())

    with pytest.raises(LLMConfigurationError, match="LLMProvider"):
        client.register_provider(object())  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="already registered"):
        client.register_provider(MockProvider())
    with pytest.raises(LLMConfigurationError, match="provider_name"):
        client.switch_provider(" ")
    with pytest.raises(LLMConfigurationError, match="not registered"):
        client.switch_provider("missing")
    with pytest.raises(LLMConfigurationError, match="provider_name"):
        client.get_provider(" ")
    with pytest.raises(LLMProviderUnavailableError, match="not registered"):
        client.get_provider("missing")


def test_client_requires_registered_provider() -> None:
    client = LLMClient(make_config())

    with pytest.raises(LLMProviderUnavailableError, match="no LLM provider"):
        client.generate(make_request())


def test_client_rejects_non_request() -> None:
    client = LLMClient(make_config(), provider=MockProvider())

    with pytest.raises(TypeError, match="LLMRequest"):
        client.generate("prompt")  # type: ignore[arg-type]


def test_client_enforces_request_bounds() -> None:
    client = LLMClient(make_config(), provider=MockProvider())

    with pytest.raises(LLMConfigurationError, match="model"):
        client.generate(make_request(model="other-model"))
    with pytest.raises(LLMConfigurationError, match="max_prompt_chars"):
        client.generate(make_request(prompt="x" * 65))
    with pytest.raises(LLMConfigurationError, match="max_tokens"):
        client.generate(make_request(max_tokens=33))
    with pytest.raises(LLMConfigurationError, match="temperature"):
        client.generate(make_request(temperature=0.3))


def test_client_fails_when_provider_is_unavailable() -> None:
    log = EventLog()
    provider = MockProvider(available=False)
    client = LLMClient(make_config(), provider=provider, event_log=log)

    with pytest.raises(LLMProviderUnavailableError, match="unavailable"):
        client.generate(make_request())

    assert provider.call_count() == 0
    assert log.get_events_by_type(LLM_REQUEST_FAILED)


def test_client_enforces_timeout_with_injected_clock() -> None:
    clock = ManualClock()
    provider = MockProvider(clock=clock, latency_seconds=6.0)
    client = LLMClient(
        make_config(timeout_seconds=5.0),
        provider=provider,
        clock=clock,
    )

    with pytest.raises(LLMTimeoutError, match="timeout"):
        client.generate(make_request())


def test_client_propagates_provider_timeout_and_errors() -> None:
    timeout_provider = MockProvider(timeout=True)
    timeout_client = LLMClient(make_config(), provider=timeout_provider)
    with pytest.raises(LLMTimeoutError):
        timeout_client.generate(make_request())

    unavailable = StubProvider(error=LLMProviderUnavailableError("down"))
    unavailable_client = LLMClient(make_config(), provider=unavailable)
    with pytest.raises(LLMProviderUnavailableError, match="down"):
        unavailable_client.generate(make_request())

    failing = StubProvider(error=LLMError("provider failed"))
    failing_client = LLMClient(make_config(), provider=failing)
    with pytest.raises(LLMError, match="provider failed"):
        failing_client.generate(make_request())

    crashing = StubProvider(error=RuntimeError("boom"))
    crashing_client = LLMClient(make_config(), provider=crashing)
    with pytest.raises(LLMError, match="boom"):
        crashing_client.generate(make_request())


def test_client_rejects_malformed_provider_responses() -> None:
    client = LLMClient(
        make_config(),
        provider=StubProvider(response="not-a-response"),
    )
    with pytest.raises(LLMResponseFormatError, match="LLMResponse"):
        client.generate(make_request())

    mismatch_id = LLMClient(
        make_config(),
        provider=StubProvider(response=make_response(request_id="other")),
    )
    with pytest.raises(LLMResponseFormatError, match="request_id"):
        mismatch_id.generate(make_request())

    mismatch_provider = LLMClient(
        make_config(),
        provider=StubProvider(response=make_response(provider_name="other")),
    )
    with pytest.raises(LLMResponseFormatError, match="provider_name"):
        mismatch_provider.generate(make_request())

    mismatch_model = LLMClient(
        make_config(),
        provider=StubProvider(response=make_response(model="other-model")),
    )
    with pytest.raises(LLMResponseFormatError, match="model"):
        mismatch_model.generate(make_request())


def test_client_enforces_response_usage_and_json_bounds() -> None:
    oversized = LLMClient(
        make_config(max_response_chars=4),
        provider=StubProvider(response=make_response(text="12345")),
    )
    with pytest.raises(LLMResponseFormatError, match="max_response_chars"):
        oversized.generate(make_request())

    too_many_tokens = LLMClient(
        make_config(max_tokens=2),
        provider=StubProvider(
            response=make_response(
                usage=TokenUsage(
                    prompt_tokens=1,
                    completion_tokens=3,
                    total_tokens=4,
                )
            )
        ),
    )
    with pytest.raises(LLMResponseFormatError, match="completion_tokens"):
        too_many_tokens.generate(make_request(max_tokens=2))

    invalid_json = LLMClient(
        make_config(),
        provider=StubProvider(response=make_response(text="plain")),
    )
    with pytest.raises(LLMResponseFormatError, match="JSON"):
        invalid_json.generate(make_request(expected_json=True))

    scalar_json = LLMClient(
        make_config(),
        provider=StubProvider(response=make_response(text='"hello"')),
    )
    with pytest.raises(LLMResponseFormatError, match="object or list"):
        scalar_json.generate(make_request(expected_json=True))


def test_client_accepts_expected_json_list() -> None:
    client = LLMClient(
        make_config(),
        provider=StubProvider(
            response=make_response(text='[{"operation": "create_node"}]')
        ),
    )

    response = client.generate(make_request(expected_json=True))

    assert response.text.startswith("[")


def test_client_rejects_invalid_clock_readings() -> None:
    client = LLMClient(
        make_config(),
        provider=MockProvider(),
        clock=lambda: True,  # type: ignore[return-value, arg-type]
    )
    with pytest.raises(LLMConfigurationError, match="clock must return a number"):
        client.generate(make_request())

    nan_client = LLMClient(
        make_config(),
        provider=MockProvider(),
        clock=lambda: math.nan,
    )
    with pytest.raises(LLMConfigurationError, match="finite"):
        nan_client.generate(make_request())


def test_client_uses_default_monotonic_clock() -> None:
    client = LLMClient(make_config(), provider=MockProvider(responses="ok"))

    response = client.generate(make_request())

    assert response.text == "ok"


def test_register_provider_rejects_blank_name() -> None:
    client = LLMClient(make_config())
    provider = StubProvider(provider_name=" ")

    with pytest.raises(LLMConfigurationError, match="provider_name"):
        client.register_provider(provider)


def test_complete_rejects_invalid_metadata() -> None:
    client = LLMClient(make_config(), provider=MockProvider())

    with pytest.raises(TypeError, match="metadata"):
        client.complete("prompt", "req-001", metadata=["x"])  # type: ignore[arg-type]
