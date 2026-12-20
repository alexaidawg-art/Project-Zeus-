"""Deterministic offline LLM provider for Zeus tests and local development."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from zeus.llm_interface import (
    MAX_TIMEOUT_SECONDS,
    LLMError,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    TokenUsage,
)

ResponseFactory = Callable[[LLMRequest], str]
ResponseScript = str | Mapping[str, str] | Sequence[str] | ResponseFactory


class ManualClock:
    """Deterministic monotonic clock used to simulate latency without sleeping."""

    def __init__(self, start: float = 0.0) -> None:
        if isinstance(start, bool) or not isinstance(start, (int, float)):
            raise TypeError("start must be a number")
        if not math.isfinite(start):
            raise ValueError("start must be a finite number")
        self._now = float(start)

    def __call__(self) -> float:
        """Return the current simulated monotonic time."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Advance simulated time by a non-negative finite duration."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise TypeError("seconds must be a number")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be a non-negative finite number")
        self._now += float(seconds)


class MockProvider:
    """Offline LLMProvider with scripted responses and inspectable calls."""

    def __init__(
        self,
        provider_name: str = "mock",
        *,
        model_name: str = "mock-model",
        available: bool = True,
        responses: ResponseScript | None = None,
        default_text: str = "mock response",
        latency_seconds: float = 0.0,
        clock: ManualClock | None = None,
        timeout: bool = False,
        error: BaseException | None = None,
        prompt_tokens: int = 1,
        completion_tokens: int = 1,
    ) -> None:
        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ValueError("provider_name must be a non-empty string")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(available, bool):
            raise TypeError("available must be a boolean")
        if not isinstance(default_text, str):
            raise TypeError("default_text must be a string")
        if isinstance(latency_seconds, bool) or not isinstance(
            latency_seconds, (int, float)
        ):
            raise TypeError("latency_seconds must be a number")
        if (
            not math.isfinite(latency_seconds)
            or latency_seconds < 0
            or latency_seconds > MAX_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "latency_seconds must be a finite number between 0 and "
                f"{MAX_TIMEOUT_SECONDS}"
            )
        if clock is not None and not isinstance(clock, ManualClock):
            raise TypeError("clock must be a ManualClock or None")
        if not isinstance(timeout, bool):
            raise TypeError("timeout must be a boolean")
        if error is not None and not isinstance(error, BaseException):
            raise TypeError("error must be an exception or None")
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
            raise TypeError("prompt_tokens must be an integer")
        if prompt_tokens < 0:
            raise ValueError("prompt_tokens must be non-negative")
        if isinstance(completion_tokens, bool) or not isinstance(
            completion_tokens, int
        ):
            raise TypeError("completion_tokens must be an integer")
        if completion_tokens < 0:
            raise ValueError("completion_tokens must be non-negative")

        self._provider_name = provider_name
        self._model_name = model_name
        self._available = available
        self._responses = self._normalize_responses(responses)
        self._default_text = default_text
        self._latency_seconds = float(latency_seconds)
        self._clock = clock
        self._timeout = timeout
        self._error = error
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._calls: list[LLMRequest] = []
        self._sequence_index = 0

    @property
    def provider_name(self) -> str:
        """Return the stable mock provider identity."""
        return self._provider_name

    @property
    def calls(self) -> tuple[LLMRequest, ...]:
        """Return every generate() request in call order."""
        return tuple(self._calls)

    def call_count(self) -> int:
        """Return the number of generate() calls received."""
        return len(self._calls)

    def last_request(self) -> LLMRequest | None:
        """Return the most recent generate() request, if any."""
        if not self._calls:
            return None
        return self._calls[-1]

    def is_available(self) -> bool:
        """Return whether this mock provider is currently available."""
        return self._available

    def set_available(self, available: bool) -> None:
        """Enable or disable the mock provider."""
        if not isinstance(available, bool):
            raise TypeError("available must be a boolean")
        self._available = available

    def set_timeout(self, timeout: bool) -> None:
        """Enable or disable simulated timeouts."""
        if not isinstance(timeout, bool):
            raise TypeError("timeout must be a boolean")
        self._timeout = timeout

    def set_error(self, error: BaseException | None) -> None:
        """Set or clear a simulated provider error."""
        if error is not None and not isinstance(error, BaseException):
            raise TypeError("error must be an exception or None")
        self._error = error

    def set_responses(self, responses: ResponseScript | None) -> None:
        """Replace the scripted response source."""
        self._responses = self._normalize_responses(responses)
        self._sequence_index = 0

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return a deterministic offline response for ``request``."""
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")

        self._calls.append(request)

        if not self._available:
            raise LLMProviderUnavailableError(
                f"provider is unavailable: {self._provider_name}"
            )

        if self._timeout:
            self._advance_clock(max(self._latency_seconds, 0.001))
            raise LLMTimeoutError(
                f"provider timed out: {self._provider_name}"
            )

        if self._error is not None:
            if isinstance(self._error, LLMError):
                raise self._error
            raise LLMError(
                str(self._error) or self._error.__class__.__name__
            ) from self._error

        self._advance_clock(self._latency_seconds)
        text = self._resolve_text(request)
        usage = TokenUsage(
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            total_tokens=self._prompt_tokens + self._completion_tokens,
        )
        return LLMResponse(
            request_id=request.request_id,
            provider_name=self._provider_name,
            model=request.model,
            text=text,
            usage=usage,
            latency_seconds=self._latency_seconds,
            metadata={"offline": True, "model_name": self._model_name},
        )

    def _advance_clock(self, seconds: float) -> None:
        if self._clock is None or seconds == 0:
            return
        self._clock.advance(seconds)

    def _resolve_text(self, request: LLMRequest) -> str:
        responses = self._responses
        if responses is None:
            return self._default_text
        if isinstance(responses, str):
            return responses
        if callable(responses):
            text = responses(request)
            if not isinstance(text, str):
                raise LLMError("callable mock response must return a string")
            return text
        if isinstance(responses, dict):
            if request.request_id in responses:
                return responses[request.request_id]
            if request.prompt in responses:
                return responses[request.prompt]
            return self._default_text
        if self._sequence_index >= len(responses):
            raise LLMError("mock response sequence is exhausted")
        text = responses[self._sequence_index]
        self._sequence_index += 1
        return text

    @staticmethod
    def _normalize_responses(
        responses: ResponseScript | None,
    ) -> str | dict[str, str] | tuple[str, ...] | ResponseFactory | None:
        if responses is None:
            return None
        if isinstance(responses, str):
            return responses
        if callable(responses):
            return responses
        if isinstance(responses, Mapping):
            normalized: dict[str, str] = {}
            for key, value in responses.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(
                        "response map keys must be non-empty strings"
                    )
                if not isinstance(value, str):
                    raise TypeError("response map values must be strings")
                normalized[key] = value
            return normalized
        if isinstance(responses, Sequence):
            sequence: list[str] = []
            for item in responses:
                if not isinstance(item, str):
                    raise TypeError(
                        "response sequence items must be strings"
                    )
                sequence.append(item)
            if not sequence:
                raise ValueError("response sequence must not be empty")
            return tuple(sequence)
        raise TypeError(
            "responses must be a string, mapping, sequence, callable, or None"
        )
