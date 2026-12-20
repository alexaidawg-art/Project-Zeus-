"""Provider-independent LLM interface, configuration, and client facade."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from zeus.event_log import EventLog

Clock = Callable[[], float]

MAX_TOKENS_CEILING = 4096
MAX_TIMEOUT_SECONDS = 120.0
MAX_PROMPT_CHARS_CEILING = 32_000
MAX_RESPONSE_CHARS_CEILING = 32_000
MAX_TEMPERATURE = 2.0

LLM_PROVIDER_REGISTERED = "llm_provider_registered"
LLM_PROVIDER_SWITCHED = "llm_provider_switched"
LLM_REQUEST_STARTED = "llm_request_started"
LLM_REQUEST_COMPLETED = "llm_request_completed"
LLM_REQUEST_FAILED = "llm_request_failed"


class LLMError(Exception):
    """Base error for LLM interface failures."""


class LLMConfigurationError(LLMError):
    """Raised when LLM configuration, registration, or switching is invalid."""


class LLMProviderUnavailableError(LLMError):
    """Raised when no usable provider is registered or available."""


class LLMTimeoutError(LLMError):
    """Raised when generation exceeds the configured timeout."""


class LLMResponseFormatError(LLMError):
    """Raised when a provider response fails identity, bound, or format checks."""


class LLMProposalValidationError(LLMError):
    """Raised when structured proposals fail deterministic validation."""


def _validate_text(value: object, field_name: str) -> str:
    """Ensure a required text field contains non-whitespace text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_bool(value: object, field_name: str) -> bool:
    """Ensure a flag is a real boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean")
    return value


def _validate_int(
    value: object,
    field_name: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Ensure an integer is within an inclusive range."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}")
    return value


def _validate_number(
    value: object,
    field_name: str,
    *,
    minimum: float,
    maximum: float,
    exclusive_minimum: bool = False,
) -> float:
    """Ensure a finite number is inside the configured bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be a finite number")
    if exclusive_minimum:
        if number <= minimum:
            raise ValueError(f"{field_name} must be greater than {minimum}")
    elif number < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}")
    if number > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}")
    return number


def _copy_mapping(value: object, field_name: str) -> dict[str, Any]:
    """Return a shallow copy of a dictionary field."""
    if not isinstance(value, dict):
        raise TypeError(f"{field_name} must be a dictionary")
    return dict(value)


def require_event_log(event_log: EventLog | None) -> EventLog | None:
    """Return ``event_log`` after rejecting values that are not EventLog."""
    if event_log is not None and not isinstance(event_log, EventLog):
        raise TypeError("event_log must be an EventLog or None")
    return event_log


def record_llm_event(
    event_log: EventLog | None,
    event_type: str,
    payload: dict[str, Any] | None = None,
) -> None:
    """Record an LLM lifecycle event when an EventLog is attached."""
    if event_log is None:
        return
    event_log.record(event_type, payload or {})


@dataclass(frozen=True)
class TokenUsage:
    """Immutable token accounting for one model response."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        prompt_tokens = _validate_int(
            self.prompt_tokens,
            "prompt_tokens",
            minimum=0,
        )
        completion_tokens = _validate_int(
            self.completion_tokens,
            "completion_tokens",
            minimum=0,
        )
        total_tokens = _validate_int(
            self.total_tokens,
            "total_tokens",
            minimum=0,
        )
        if total_tokens != prompt_tokens + completion_tokens:
            raise ValueError(
                "total_tokens must equal prompt_tokens plus completion_tokens"
            )


@dataclass(frozen=True)
class LLMConfig:
    """Explicit, bounded model and usage configuration."""

    provider_name: str
    model_name: str
    max_tokens: int = 256
    temperature: float = 0.0
    timeout_seconds: float = 30.0
    max_prompt_chars: int = 8_000
    max_response_chars: int = 8_000

    def __post_init__(self) -> None:
        try:
            _validate_text(self.provider_name, "provider_name")
            _validate_text(self.model_name, "model_name")
            _validate_int(
                self.max_tokens,
                "max_tokens",
                minimum=1,
                maximum=MAX_TOKENS_CEILING,
            )
            _validate_number(
                self.temperature,
                "temperature",
                minimum=0.0,
                maximum=MAX_TEMPERATURE,
            )
            _validate_number(
                self.timeout_seconds,
                "timeout_seconds",
                minimum=0.0,
                maximum=MAX_TIMEOUT_SECONDS,
                exclusive_minimum=True,
            )
            _validate_int(
                self.max_prompt_chars,
                "max_prompt_chars",
                minimum=1,
                maximum=MAX_PROMPT_CHARS_CEILING,
            )
            _validate_int(
                self.max_response_chars,
                "max_response_chars",
                minimum=1,
                maximum=MAX_RESPONSE_CHARS_CEILING,
            )
        except (TypeError, ValueError) as exc:
            raise LLMConfigurationError(str(exc)) from exc


@dataclass(frozen=True)
class LLMRequest:
    """One bounded generation request sent to a provider adapter."""

    request_id: str
    prompt: str
    model: str
    max_tokens: int | None = None
    temperature: float | None = None
    expected_json: bool = False
    expected_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_text(self.request_id, "request_id")
        _validate_text(self.prompt, "prompt")
        _validate_text(self.model, "model")
        _validate_bool(self.expected_json, "expected_json")

        if self.max_tokens is not None:
            _validate_int(
                self.max_tokens,
                "max_tokens",
                minimum=1,
                maximum=MAX_TOKENS_CEILING,
            )
        if self.temperature is not None:
            _validate_number(
                self.temperature,
                "temperature",
                minimum=0.0,
                maximum=MAX_TEMPERATURE,
            )
        if self.expected_schema is not None:
            object.__setattr__(
                self,
                "expected_schema",
                _copy_mapping(self.expected_schema, "expected_schema"),
            )
        object.__setattr__(
            self,
            "metadata",
            _copy_mapping(self.metadata, "metadata"),
        )


@dataclass(frozen=True)
class LLMResponse:
    """One untrusted provider response with usage and latency data."""

    request_id: str
    provider_name: str
    model: str
    text: str
    usage: TokenUsage
    latency_seconds: float
    finish_reason: str = "stop"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_text(self.request_id, "request_id")
        _validate_text(self.provider_name, "provider_name")
        _validate_text(self.model, "model")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be a TokenUsage")
        object.__setattr__(
            self,
            "latency_seconds",
            _validate_number(
                self.latency_seconds,
                "latency_seconds",
                minimum=0.0,
                maximum=MAX_TIMEOUT_SECONDS,
            ),
        )
        _validate_text(self.finish_reason, "finish_reason")
        object.__setattr__(
            self,
            "metadata",
            _copy_mapping(self.metadata, "metadata"),
        )


@runtime_checkable
class LLMProvider(Protocol):
    """Adapter contract implemented by every replaceable model provider."""

    @property
    def provider_name(self) -> str:
        """Return the stable provider identity."""
        ...

    def is_available(self) -> bool:
        """Return whether the provider can currently accept requests."""
        ...

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate one response for a validated request."""
        ...


def parse_json_value(text: str) -> Any:
    """Parse JSON text and reject non-JSON or non-standard constants."""
    if not isinstance(text, str) or not text.strip():
        raise LLMResponseFormatError("response text must be non-empty JSON")

    def _reject_constant(value: str) -> None:
        raise LLMResponseFormatError(
            f"non-standard JSON constant is not allowed: {value}"
        )

    try:
        return json.loads(text, parse_constant=_reject_constant)
    except LLMResponseFormatError:
        raise
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError("response text is not valid JSON") from exc


class LLMClient:
    """Enforce configuration bounds and route requests to a swapped provider.

    Providers may be registered and switched at runtime. Connectome Core and
    agent identity logic remain unaware of the active adapter.
    """

    def __init__(
        self,
        config: LLMConfig,
        provider: LLMProvider | None = None,
        event_log: EventLog | None = None,
        clock: Clock | None = None,
    ) -> None:
        if not isinstance(config, LLMConfig):
            raise LLMConfigurationError("config must be an LLMConfig")
        if clock is not None and not callable(clock):
            raise LLMConfigurationError("clock must be callable or None")

        self.config = config
        self.event_log = require_event_log(event_log)
        self._clock: Clock = time.monotonic if clock is None else clock
        self._providers: dict[str, LLMProvider] = {}
        self._active_provider_name: str | None = None

        if provider is not None:
            if provider.provider_name != config.provider_name:
                raise LLMConfigurationError(
                    "provider_name does not match configured provider_name"
                )
            self.register_provider(provider)

    @property
    def active_provider_name(self) -> str | None:
        """Return the currently selected provider name, if any."""
        return self._active_provider_name

    def registered_providers(self) -> tuple[str, ...]:
        """Return registered provider names in insertion order."""
        return tuple(self._providers)

    def register_provider(self, provider: LLMProvider) -> None:
        """Register a provider adapter without changing Connectome Core."""
        self._require_provider(provider)
        name = provider.provider_name
        if name in self._providers:
            raise LLMConfigurationError(
                f"provider already registered: {name}"
            )
        self._providers[name] = provider
        record_llm_event(
            self.event_log,
            LLM_PROVIDER_REGISTERED,
            {"provider_name": name},
        )
        if self._active_provider_name is None:
            self._active_provider_name = name

    def switch_provider(self, provider_name: str) -> None:
        """Select a previously registered provider by name."""
        try:
            name = _validate_text(provider_name, "provider_name")
        except ValueError as exc:
            raise LLMConfigurationError(str(exc)) from exc
        if name not in self._providers:
            raise LLMConfigurationError(
                f"provider is not registered: {name}"
            )
        previous = self._active_provider_name
        self._active_provider_name = name
        record_llm_event(
            self.event_log,
            LLM_PROVIDER_SWITCHED,
            {
                "provider_name": name,
                "previous_provider_name": previous,
            },
        )

    def get_provider(self, provider_name: str | None = None) -> LLMProvider:
        """Return a registered provider, defaulting to the active adapter."""
        if provider_name is None:
            if self._active_provider_name is None:
                raise LLMProviderUnavailableError(
                    "no LLM provider is registered"
                )
            name = self._active_provider_name
        else:
            try:
                name = _validate_text(provider_name, "provider_name")
            except ValueError as exc:
                raise LLMConfigurationError(str(exc)) from exc
            if name not in self._providers:
                raise LLMProviderUnavailableError(
                    f"provider is not registered: {name}"
                )
        return self._providers[name]

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate one bounded response through the active provider."""
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")

        provider = self.get_provider()
        self._enforce_request_bounds(request)

        if not provider.is_available():
            error = LLMProviderUnavailableError(
                f"provider is unavailable: {provider.provider_name}"
            )
            self._record_failure(request, provider.provider_name, error)
            raise error

        record_llm_event(
            self.event_log,
            LLM_REQUEST_STARTED,
            self._request_payload(request, provider.provider_name),
        )

        started_at = self._read_clock()
        try:
            response = provider.generate(request)
        except LLMTimeoutError as exc:
            self._record_failure(request, provider.provider_name, exc)
            raise
        except LLMProviderUnavailableError as exc:
            self._record_failure(request, provider.provider_name, exc)
            raise
        except LLMError as exc:
            self._record_failure(request, provider.provider_name, exc)
            raise
        except Exception as exc:
            wrapped = LLMError(str(exc) or exc.__class__.__name__)
            self._record_failure(request, provider.provider_name, wrapped)
            raise wrapped from exc

        elapsed = self._read_clock() - started_at
        if elapsed > self.config.timeout_seconds:
            timeout_error = LLMTimeoutError(
                "generation exceeded timeout of "
                f"{self.config.timeout_seconds} seconds"
            )
            self._record_failure(
                request,
                provider.provider_name,
                timeout_error,
            )
            raise timeout_error

        try:
            self._validate_response(request, provider.provider_name, response)
        except LLMError as exc:
            self._record_failure(request, provider.provider_name, exc)
            raise

        record_llm_event(
            self.event_log,
            LLM_REQUEST_COMPLETED,
            {
                **self._request_payload(request, provider.provider_name),
                "latency_seconds": elapsed,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        )
        return response

    def complete(
        self,
        prompt: str,
        request_id: str,
        *,
        expected_json: bool = False,
        expected_schema: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Build a request from the active configuration and generate."""
        request = LLMRequest(
            request_id=request_id,
            prompt=prompt,
            model=self.config.model_name,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            expected_json=expected_json,
            expected_schema=expected_schema,
            metadata={} if metadata is None else metadata,
        )
        return self.generate(request)

    def _enforce_request_bounds(self, request: LLMRequest) -> None:
        if request.model != self.config.model_name:
            raise LLMConfigurationError(
                "request model does not match configured model_name"
            )
        if len(request.prompt) > self.config.max_prompt_chars:
            raise LLMConfigurationError(
                "prompt exceeds configured max_prompt_chars"
            )

        max_tokens = (
            self.config.max_tokens
            if request.max_tokens is None
            else request.max_tokens
        )
        if max_tokens > self.config.max_tokens:
            raise LLMConfigurationError(
                "request max_tokens exceeds configured max_tokens"
            )

        temperature = (
            self.config.temperature
            if request.temperature is None
            else request.temperature
        )
        if temperature > self.config.temperature:
            raise LLMConfigurationError(
                "request temperature exceeds configured temperature"
            )

    def _validate_response(
        self,
        request: LLMRequest,
        provider_name: str,
        response: object,
    ) -> None:
        if not isinstance(response, LLMResponse):
            raise LLMResponseFormatError(
                "provider must return an LLMResponse"
            )
        if response.request_id != request.request_id:
            raise LLMResponseFormatError(
                "response request_id does not match the request"
            )
        if response.provider_name != provider_name:
            raise LLMResponseFormatError(
                "response provider_name does not match the active provider"
            )
        if response.model != request.model:
            raise LLMResponseFormatError(
                "response model does not match the request"
            )
        if len(response.text) > self.config.max_response_chars:
            raise LLMResponseFormatError(
                "response exceeds configured max_response_chars"
            )

        max_tokens = (
            self.config.max_tokens
            if request.max_tokens is None
            else request.max_tokens
        )
        if response.usage.completion_tokens > max_tokens:
            raise LLMResponseFormatError(
                "completion_tokens exceed the request max_tokens bound"
            )

        if request.expected_json:
            payload = parse_json_value(response.text)
            if not isinstance(payload, (dict, list)):
                raise LLMResponseFormatError(
                    "expected JSON object or list"
                )

    def _record_failure(
        self,
        request: LLMRequest,
        provider_name: str,
        error: Exception,
    ) -> None:
        record_llm_event(
            self.event_log,
            LLM_REQUEST_FAILED,
            {
                **self._request_payload(request, provider_name),
                "error": str(error) or error.__class__.__name__,
                "error_type": error.__class__.__name__,
            },
        )

    @staticmethod
    def _request_payload(
        request: LLMRequest,
        provider_name: str,
    ) -> dict[str, Any]:
        return {
            "request_id": request.request_id,
            "provider_name": provider_name,
            "model": request.model,
            "expected_json": request.expected_json,
        }

    def _read_clock(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LLMConfigurationError("clock must return a number")
        if not math.isfinite(value):
            raise LLMConfigurationError(
                "clock must return a finite number"
            )
        return float(value)

    @staticmethod
    def _require_provider(provider: object) -> None:
        if not isinstance(provider, LLMProvider):
            raise LLMConfigurationError(
                "provider must implement the LLMProvider contract"
            )
        try:
            _validate_text(provider.provider_name, "provider_name")
        except ValueError as exc:
            raise LLMConfigurationError(str(exc)) from exc
