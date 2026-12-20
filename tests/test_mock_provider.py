"""Tests for the deterministic offline MockProvider."""

import math

import pytest

from zeus.llm_interface import (
    LLMError,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMTimeoutError,
)
from zeus.mock_provider import ManualClock, MockProvider


def make_request(
    request_id: str = "req-001",
    prompt: str = "Propose a node",
) -> LLMRequest:
    return LLMRequest(
        request_id=request_id,
        prompt=prompt,
        model="mock-model",
    )


def test_manual_clock_advances_deterministically() -> None:
    clock = ManualClock(start=1.5)

    assert clock() == 1.5
    clock.advance(0.5)
    assert clock() == 2.0


@pytest.mark.parametrize("start", [True, "0", math.inf])
def test_manual_clock_rejects_invalid_start(start: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        ManualClock(start=start)  # type: ignore[arg-type]


@pytest.mark.parametrize("seconds", [True, "1", -0.1, math.nan])
def test_manual_clock_rejects_invalid_advance(seconds: object) -> None:
    clock = ManualClock()

    with pytest.raises((TypeError, ValueError)):
        clock.advance(seconds)  # type: ignore[arg-type]


def test_mock_provider_returns_default_text() -> None:
    provider = MockProvider()
    request = make_request()

    response = provider.generate(request)

    assert provider.provider_name == "mock"
    assert provider.is_available() is True
    assert response.text == "mock response"
    assert response.request_id == "req-001"
    assert response.usage.total_tokens == 2
    assert response.metadata["offline"] is True
    assert provider.call_count() == 1
    assert provider.last_request() is request
    assert provider.calls == (request,)


def test_mock_provider_supports_constant_mapped_and_callable_responses() -> None:
    constant = MockProvider(responses="constant")
    mapped = MockProvider(
        responses={
            "req-001": "by-id",
            "special prompt": "by-prompt",
        }
    )
    callable_provider = MockProvider(
        responses=lambda request: f"echo:{request.request_id}"
    )

    assert constant.generate(make_request()).text == "constant"
    assert mapped.generate(make_request()).text == "by-id"
    assert mapped.generate(
        make_request(request_id="req-002", prompt="special prompt")
    ).text == "by-prompt"
    assert mapped.generate(
        make_request(request_id="req-003", prompt="unknown")
    ).text == "mock response"
    assert callable_provider.generate(make_request()).text == "echo:req-001"


def test_mock_provider_consumes_scripted_sequence() -> None:
    provider = MockProvider(responses=["first", "second"])

    assert provider.generate(make_request()).text == "first"
    assert provider.generate(make_request(request_id="req-002")).text == "second"
    with pytest.raises(LLMError, match="exhausted"):
        provider.generate(make_request(request_id="req-003"))


def test_mock_provider_simulates_latency_with_clock() -> None:
    clock = ManualClock()
    provider = MockProvider(clock=clock, latency_seconds=1.25)

    response = provider.generate(make_request())

    assert clock() == 1.25
    assert response.latency_seconds == 1.25


def test_mock_provider_simulates_unavailability_timeout_and_errors() -> None:
    unavailable = MockProvider(available=False)
    with pytest.raises(LLMProviderUnavailableError):
        unavailable.generate(make_request())

    clock = ManualClock()
    timed_out = MockProvider(timeout=True, clock=clock, latency_seconds=0.5)
    with pytest.raises(LLMTimeoutError):
        timed_out.generate(make_request())
    assert clock() == 0.5

    llm_error = MockProvider(error=LLMError("scripted failure"))
    with pytest.raises(LLMError, match="scripted failure"):
        llm_error.generate(make_request())

    wrapped = MockProvider(error=RuntimeError("raw failure"))
    with pytest.raises(LLMError, match="raw failure"):
        wrapped.generate(make_request())


def test_mock_provider_setters_update_behavior() -> None:
    provider = MockProvider()
    provider.set_available(False)
    assert provider.is_available() is False
    provider.set_available(True)

    provider.set_timeout(True)
    with pytest.raises(LLMTimeoutError):
        provider.generate(make_request())
    provider.set_timeout(False)

    provider.set_error(LLMError("later"))
    with pytest.raises(LLMError, match="later"):
        provider.generate(make_request(request_id="req-002"))
    provider.set_error(None)

    provider.set_responses(["updated"])
    assert provider.generate(make_request(request_id="req-003")).text == "updated"


def test_mock_provider_rejects_invalid_construction() -> None:
    with pytest.raises(ValueError, match="provider_name"):
        MockProvider(" ")
    with pytest.raises(ValueError, match="model_name"):
        MockProvider(model_name="")
    with pytest.raises(TypeError, match="available"):
        MockProvider(available=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="default_text"):
        MockProvider(default_text=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="latency_seconds"):
        MockProvider(latency_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="latency_seconds"):
        MockProvider(latency_seconds=-1)
    with pytest.raises(TypeError, match="clock"):
        MockProvider(clock=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="timeout"):
        MockProvider(timeout=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="error"):
        MockProvider(error="boom")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="prompt_tokens"):
        MockProvider(prompt_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prompt_tokens"):
        MockProvider(prompt_tokens=-1)
    with pytest.raises(TypeError, match="completion_tokens"):
        MockProvider(completion_tokens=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="completion_tokens"):
        MockProvider(completion_tokens=-1)


def test_mock_provider_rejects_invalid_response_scripts() -> None:
    with pytest.raises(ValueError, match="keys"):
        MockProvider(responses={"": "text"})
    with pytest.raises(TypeError, match="values"):
        MockProvider(responses={"req-001": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="sequence"):
        MockProvider(responses=[1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="empty"):
        MockProvider(responses=[])
    with pytest.raises(TypeError, match="responses"):
        MockProvider(responses=12)  # type: ignore[arg-type]


def test_mock_provider_rejects_invalid_runtime_inputs() -> None:
    provider = MockProvider()

    with pytest.raises(TypeError, match="LLMRequest"):
        provider.generate("prompt")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="available"):
        provider.set_available("yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="timeout"):
        provider.set_timeout("yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="error"):
        provider.set_error("boom")  # type: ignore[arg-type]


def test_mock_provider_callable_must_return_string() -> None:
    provider = MockProvider(responses=lambda request: 12)  # type: ignore[arg-type, return-value]

    with pytest.raises(LLMError, match="string"):
        provider.generate(make_request())


def test_mock_provider_last_request_is_none_before_calls() -> None:
    provider = MockProvider()

    assert provider.last_request() is None
    assert provider.calls == ()


def test_timeout_without_clock_still_raises() -> None:
    provider = MockProvider(timeout=True)

    with pytest.raises(LLMTimeoutError):
        provider.generate(make_request())
