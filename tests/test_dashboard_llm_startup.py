"""Verify dashboard startup routes live turns to an explicitly selected adapter."""

from __future__ import annotations

import json
from typing import Any

import pytest

from zeus.dashboard_server import DashboardServer, create_dashboard_service_from_env, main
from zeus.dashboard_service import DashboardService, create_demo_dashboard_service
from zeus.llm_interface import LLMConfig, LLMConfigurationError


@pytest.mark.parametrize(
    ("name", "credential", "model"),
    [
        ("github-models", "GITHUB_TOKEN", "openai/gpt-4o-mini"),
        ("groq", "ZEUS_LLM_API_KEY", "llama-3.1-8b-instant"),
        ("openrouter", "ZEUS_LLM_API_KEY", "openai/gpt-4o-mini"),
        ("ollama", None, "llama3.2"),
    ],
)
def test_real_provider_presets(name: str, credential: str | None, model: str) -> None:
    env = {"ZEUS_LLM_PROVIDER": name}
    if credential is not None:
        env[credential] = "test-key"
    service = create_dashboard_service_from_env(env)
    assert service.llm_config is not None
    assert service.llm_config.provider_name == name
    assert service.llm_config.model_name == model


def test_unconfigured_dashboard_stays_offline() -> None:
    service = create_dashboard_service_from_env({})
    assert service.llm_config is not None
    assert service.llm_config.provider_name == "mock"
    service.ingest_live_comment("Viewer", "Hello Zeus!")
    assert service.advance_live_turn()["turn"]["reply_text"] == (
        "Welcome in. Ask me anything about the show."
    )


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"ZEUS_LLM_PROVIDER": ""}, "ZEUS_LLM_PROVIDER must be"),
        ({"ZEUS_LLM_PROVIDER": "unknown"}, "ZEUS_LLM_PROVIDER must be"),
        ({"ZEUS_LLM_PROVIDER": "groq"}, "ZEUS_LLM_API_KEY"),
        ({"ZEUS_LLM_PROVIDER": "openrouter", "ZEUS_LLM_API_KEY": " "}, "ZEUS_LLM_API_KEY"),
        ({"ZEUS_LLM_PROVIDER": "github-models"}, "GITHUB_TOKEN"),
        ({"ZEUS_LLM_PROVIDER": "ollama", "ZEUS_LLM_MODEL": " "}, "default_model"),
        ({"ZEUS_LLM_MODEL": "orphan-model"}, "ZEUS_LLM_MODEL requires"),
    ],
)
def test_invalid_explicit_config_does_not_fall_back(
    env: dict[str, str], message: str
) -> None:
    with pytest.raises(LLMConfigurationError, match=message):
        create_dashboard_service_from_env(env)


def test_service_rejects_partial_provider_config() -> None:
    with pytest.raises(LLMConfigurationError, match="supplied together"):
        create_demo_dashboard_service(
            live_config=LLMConfig(provider_name="mock", model_name="mock-offline")
        )


@pytest.mark.parametrize("go_live", [False, True])
def test_cli_startup_routes_real_live_turn_through_adapter(
    monkeypatch: pytest.MonkeyPatch, go_live: bool
) -> None:
    requests: list[dict[str, Any]] = []
    started: list[str | None] = []
    monkeypatch.setenv("ZEUS_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("ZEUS_LLM_MODEL", "rehearsal-model")
    monkeypatch.delenv("ZEUS_TIKTOK_USERNAME", raising=False)

    def fake_transport(request: Any, timeout: float) -> bytes:
        assert request.full_url == "http://127.0.0.1:11434/v1/chat/completions"
        assert timeout > 0
        requests.append(json.loads(request.data))
        return json.dumps(
            {
                "model": "rehearsal-model",
                "choices": [{"message": {"content": "Let's build a game tonight."}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 6, "total_tokens": 36},
            }
        ).encode()

    def fake_go_live(self: DashboardService, username: str | None = None) -> dict[str, Any]:
        started.append(username)
        return {}

    def fake_serve(self: DashboardServer) -> None:
        service = self.service
        assert service.llm_config is not None
        assert service.llm_config.model_name == "rehearsal-model"
        assert service.get_live_state()["animation_state"] == "idle"
        assert service.ingest_live_comment("Viewer", "What should we build?")["queued"]
        assert service.get_live_state()["animation_state"] == "thinking"
        turn = service.advance_live_turn()["turn"]
        assert turn["reply_text"] == "Let's build a game tonight."
        assert service.get_live_state()["animation_state"] == "talking"
        service.advance_live_turn()
        assert service.get_live_state()["animation_state"] == "idle"
        raise KeyboardInterrupt

    monkeypatch.setattr("zeus.openai_compatible_provider.urllib_transport", fake_transport)
    monkeypatch.setattr(DashboardServer, "serve_forever", fake_serve)
    monkeypatch.setattr(DashboardService, "go_live", fake_go_live)
    argv = ["--port", "0"] + (["--go-live"] if go_live else [])
    main(argv=argv)
    assert len(requests) == 1
    assert requests[0]["model"] == "rehearsal-model"
    assert "What should we build?" in requests[0]["messages"][0]["content"]
    assert started == ([None] if go_live else [])
