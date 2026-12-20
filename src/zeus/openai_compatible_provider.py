"""Opt-in OpenAI-compatible LLMProvider adapter using stdlib HTTP."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from zeus.llm_interface import (
    LLMConfigurationError,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    LLMTimeoutError,
    TokenUsage,
)

Transport = Callable[[urllib.request.Request, float], Any]
Clock = Callable[[], float]

DEFAULT_API_KEY_ENV_VAR = "ZEUS_LLM_API_KEY"
DEFAULT_TIMEOUT_SECONDS = 30.0
GITHUB_MODELS_BASE_URL = "https://models.github.ai/inference"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_SECRET_HEADER_NAMES = frozenset(
    {
        "authorization",
        "api-key",
        "api_key",
        "x-api-key",
        "proxy-authorization",
    }
)
_AUTH_PATTERN = re.compile(
    r"(?i)(authorization\s*[:=]\s*)(\S+)|((?:bearer|token)\s+)\S+"
)


def _validate_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LLMConfigurationError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise LLMConfigurationError(f"{field_name} must be a boolean")
    return value


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _AUTH_PATTERN.sub(
        lambda match: f"{match.group(1) or match.group(3)}[REDACTED]",
        redacted,
    )
    return redacted


def _copy_headers(value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise LLMConfigurationError("extra_headers must be a mapping or None")
    headers: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise LLMConfigurationError(
                "extra_headers keys must be non-empty strings"
            )
        if not isinstance(item, str):
            raise LLMConfigurationError("extra_headers values must be strings")
        if key.strip().lower() in _SECRET_HEADER_NAMES:
            raise LLMConfigurationError(
                "extra_headers must not include secret or authorization headers"
            )
        headers[key.strip()] = item
    return headers


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Validated settings for an OpenAI-compatible chat completions endpoint."""

    base_url: str
    default_model: str
    provider_name: str
    api_key_env_var: str | None = DEFAULT_API_KEY_ENV_VAR
    extra_headers: dict[str, str] = field(default_factory=dict)
    allow_empty_api_key: bool = False

    def __post_init__(self) -> None:
        base_url = _validate_text(self.base_url, "base_url").rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise LLMConfigurationError(
                "base_url must start with http:// or https://"
            )
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(
            self,
            "default_model",
            _validate_text(self.default_model, "default_model"),
        )
        object.__setattr__(
            self,
            "provider_name",
            _validate_text(self.provider_name, "provider_name"),
        )
        if self.api_key_env_var is not None:
            object.__setattr__(
                self,
                "api_key_env_var",
                _validate_text(self.api_key_env_var, "api_key_env_var"),
            )
        object.__setattr__(self, "extra_headers", _copy_headers(self.extra_headers))
        allow_empty = _validate_bool(
            self.allow_empty_api_key,
            "allow_empty_api_key",
        )
        if not allow_empty and self.api_key_env_var is None:
            raise LLMConfigurationError(
                "api_key_env_var is required unless allow_empty_api_key is True"
            )
        if parsed.scheme == "https" and not allow_empty:
            _validate_text(self.api_key_env_var, "api_key_env_var")


def create_github_models_config(
    model: str = "openai/gpt-4o-mini",
    api_key_env_var: str = "GITHUB_TOKEN",
) -> OpenAICompatibleConfig:
    """Return a GitHub Models preset that reads GITHUB_TOKEN by default."""
    return OpenAICompatibleConfig(
        base_url=GITHUB_MODELS_BASE_URL,
        default_model=model,
        provider_name="github-models",
        api_key_env_var=api_key_env_var,
        allow_empty_api_key=False,
    )


def create_ollama_config(
    model: str = "llama3.2",
    base_url: str = OLLAMA_BASE_URL,
) -> OpenAICompatibleConfig:
    """Return a local Ollama preset that does not require an API key."""
    return OpenAICompatibleConfig(
        base_url=base_url,
        default_model=model,
        provider_name="ollama",
        api_key_env_var=None,
        allow_empty_api_key=True,
    )


def create_groq_config(
    model: str = "llama-3.1-8b-instant",
    api_key_env_var: str = DEFAULT_API_KEY_ENV_VAR,
) -> OpenAICompatibleConfig:
    """Return a Groq OpenAI-compatible preset."""
    return OpenAICompatibleConfig(
        base_url=GROQ_BASE_URL,
        default_model=model,
        provider_name="groq",
        api_key_env_var=api_key_env_var,
        allow_empty_api_key=False,
    )


def create_openrouter_config(
    model: str = "openai/gpt-4o-mini",
    api_key_env_var: str = DEFAULT_API_KEY_ENV_VAR,
) -> OpenAICompatibleConfig:
    """Return an OpenRouter OpenAI-compatible preset."""
    return OpenAICompatibleConfig(
        base_url=OPENROUTER_BASE_URL,
        default_model=model,
        provider_name="openrouter",
        api_key_env_var=api_key_env_var,
        allow_empty_api_key=False,
    )


def urllib_transport(request: urllib.request.Request, timeout: float) -> Any:
    """Default transport that delegates to stdlib urllib.request.urlopen."""
    return urllib.request.urlopen(request, timeout=timeout)


class OpenAICompatibleProvider:
    """LLMProvider adapter for OpenAI-compatible /chat/completions APIs."""

    def __init__(
        self,
        config: OpenAICompatibleConfig,
        *,
        transport: Transport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        clock: Clock | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(config, OpenAICompatibleConfig):
            raise LLMConfigurationError(
                "config must be an OpenAICompatibleConfig"
            )
        if transport is not None and not callable(transport):
            raise LLMConfigurationError("transport must be callable or None")
        if isinstance(timeout_seconds, bool) or not isinstance(
            timeout_seconds, (int, float)
        ):
            raise LLMConfigurationError("timeout_seconds must be a number")
        if timeout_seconds <= 0:
            raise LLMConfigurationError("timeout_seconds must be greater than 0")
        if clock is not None and not callable(clock):
            raise LLMConfigurationError("clock must be callable or None")
        if environ is not None and not isinstance(environ, Mapping):
            raise LLMConfigurationError("environ must be a mapping or None")

        self._config = config
        self._transport: Transport = (
            urllib_transport if transport is None else transport
        )
        self._timeout_seconds = float(timeout_seconds)
        self._clock: Clock = time.monotonic if clock is None else clock
        self._environ = environ

    @property
    def provider_name(self) -> str:
        """Return the stable provider identity."""
        return self._config.provider_name

    @property
    def config(self) -> OpenAICompatibleConfig:
        """Return the validated adapter configuration."""
        return self._config

    def is_available(self) -> bool:
        """Return whether credentials are present for this endpoint."""
        if self._config.allow_empty_api_key:
            return True
        return bool(self._read_api_key())

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Call /chat/completions and map the JSON body to an LLMResponse."""
        if not isinstance(request, LLMRequest):
            raise TypeError("request must be an LLMRequest")
        if not self.is_available():
            raise LLMConfigurationError(
                "API key environment variable is missing or empty"
            )

        api_key = self._read_api_key()
        secrets = self._secret_values(api_key)
        http_request = self._build_http_request(request, api_key)
        started_at = self._read_clock()
        try:
            raw = self._transport(http_request, self._timeout_seconds)
            payload_bytes = self._read_payload(raw)
        except LLMTimeoutError:
            raise
        except LLMProviderUnavailableError:
            raise
        except LLMResponseFormatError:
            raise
        except LLMConfigurationError:
            raise
        except TimeoutError as exc:
            raise LLMTimeoutError(
                self._safe_message("provider timed out", secrets)
            ) from exc
        except urllib.error.HTTPError as exc:
            raise self._map_http_error(exc, secrets) from exc
        except urllib.error.URLError as exc:
            raise self._map_url_error(exc, secrets) from exc
        except OSError as exc:
            raise LLMProviderUnavailableError(
                self._safe_message(
                    f"provider connection failed: {exc.__class__.__name__}",
                    secrets,
                )
            ) from exc
        except Exception as exc:
            raise LLMProviderUnavailableError(
                self._safe_message(
                    f"provider request failed: {exc.__class__.__name__}",
                    secrets,
                )
            ) from exc

        latency = max(0.0, self._read_clock() - started_at)
        return self._parse_response(request, payload_bytes, latency, secrets)

    def _read_api_key(self) -> str:
        env_var = self._config.api_key_env_var
        if env_var is None:
            return ""
        source = os.environ if self._environ is None else self._environ
        value = source.get(env_var, "")
        if not isinstance(value, str):
            return ""
        return value.strip()

    def _secret_values(self, api_key: str) -> tuple[str, ...]:
        secrets = [api_key] if api_key else []
        return tuple(secrets)

    def _build_http_request(
        self,
        request: LLMRequest,
        api_key: str,
    ) -> urllib.request.Request:
        body = {
            "model": request.model or self._config.default_model,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        encoded = json.dumps(
            {key: value for key, value in body.items() if value is not None}
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._config.extra_headers,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        url = f"{self._config.base_url}/chat/completions"
        return urllib.request.Request(
            url,
            data=encoded,
            headers=headers,
            method="POST",
        )

    def _read_payload(self, raw: object) -> bytes:
        if isinstance(raw, (bytes, bytearray)):
            payload = bytes(raw)
        elif hasattr(raw, "read"):
            payload = raw.read()
            closer = getattr(raw, "close", None)
            if callable(closer):
                closer()
        else:
            raise LLMResponseFormatError(
                "transport must return bytes or a readable response"
            )
        if not isinstance(payload, (bytes, bytearray)):
            raise LLMResponseFormatError("provider response body must be bytes")
        status = getattr(raw, "status", None)
        if isinstance(status, int) and status >= 400:
            raise LLMProviderUnavailableError(
                f"provider returned HTTP {status}"
            )
        return bytes(payload)

    def _parse_response(
        self,
        request: LLMRequest,
        payload_bytes: bytes,
        latency_seconds: float,
        secrets: tuple[str, ...],
    ) -> LLMResponse:
        try:
            decoded = payload_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LLMResponseFormatError(
                "provider response is not valid UTF-8"
            ) from exc
        try:
            payload = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise LLMResponseFormatError(
                self._safe_message("provider response is not valid JSON", secrets)
            ) from exc
        if not isinstance(payload, dict):
            raise LLMResponseFormatError("provider response must be a JSON object")

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseFormatError("provider response is missing choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise LLMResponseFormatError("provider choice must be an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMResponseFormatError("provider choice is missing message")
        text = message.get("content")
        if not isinstance(text, str):
            raise LLMResponseFormatError("provider message content must be a string")

        usage = self._parse_usage(payload.get("usage"))
        finish_reason = first.get("finish_reason") or "stop"
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            finish_reason = "stop"
        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            model = request.model
        return LLMResponse(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model=request.model,
            text=text,
            usage=usage,
            latency_seconds=min(latency_seconds, 120.0),
            finish_reason=finish_reason.strip(),
            metadata={"endpoint": "chat/completions", "response_model": model},
        )

    def _parse_usage(self, usage: object) -> TokenUsage:
        if not isinstance(usage, dict):
            raise LLMResponseFormatError("provider response is missing usage")
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
            raise LLMResponseFormatError("prompt_tokens must be an integer")
        if isinstance(completion_tokens, bool) or not isinstance(
            completion_tokens, int
        ):
            raise LLMResponseFormatError("completion_tokens must be an integer")
        if total_tokens is None:
            total_tokens = prompt_tokens + completion_tokens
        if isinstance(total_tokens, bool) or not isinstance(total_tokens, int):
            raise LLMResponseFormatError("total_tokens must be an integer")
        try:
            return TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
        except (TypeError, ValueError) as exc:
            raise LLMResponseFormatError(str(exc)) from exc

    def _map_http_error(
        self,
        error: urllib.error.HTTPError,
        secrets: tuple[str, ...],
    ) -> LLMTimeoutError | LLMProviderUnavailableError:
        status = getattr(error, "code", None)
        if status in {408, 504}:
            return LLMTimeoutError(
                self._safe_message("provider timed out", secrets)
            )
        return LLMProviderUnavailableError(
            self._safe_message(
                f"provider returned HTTP {status}",
                secrets,
            )
        )

    def _map_url_error(
        self,
        error: urllib.error.URLError,
        secrets: tuple[str, ...],
    ) -> LLMTimeoutError | LLMProviderUnavailableError:
        reason = error.reason
        reason_text = str(reason) if reason is not None else "unavailable"
        if isinstance(reason, TimeoutError) or "timed out" in reason_text.lower():
            return LLMTimeoutError(
                self._safe_message("provider timed out", secrets)
            )
        return LLMProviderUnavailableError(
            self._safe_message(
                f"provider connection failed: {reason_text}",
                secrets,
            )
        )

    def _safe_message(self, message: str, secrets: tuple[str, ...]) -> str:
        return _redact_text(message, secrets)

    def _read_clock(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LLMConfigurationError("clock must return a number")
        return float(value)
