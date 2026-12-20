# Project Zeus: Live Host and Short-Form Video Specification

Version: 0.1
Status: Proposed for approval
Dependency: Replaceable LLM Interface (M03)

## 1. Objective

Add a deterministic Live Host layer that can answer viewer comments during a live show without coupling Connectome Core to any model vendor, video stack, or social platform.

Language-model output remains untrusted. Deterministic code moderates comments, ranks them fairly, bounds persona prompts, sanitizes replies, and records inspectable events. The host must never read secrets, URLs, or email addresses aloud.

This work is split into two pull requests.

## 2. Two-part architecture

### Part 1 (this PR #7): provider adapter and Live Show Engine

In scope:

- An opt-in OpenAI-compatible `LLMProvider` adapter that talks to `/chat/completions`.
- Presets for GitHub Models, local Ollama, Groq, and OpenRouter.
- Credentials read only from environment variables.
- A deterministic `LiveShowEngine` with:
  - pre-LLM moderation and safety filtering
  - a NEURAL-style fairness priority queue
  - persona response shaping and gift-coin word-count scaling
  - crisis routing to a 988 help line
  - `EventLog` observability
- Offline tests that mock HTTP transport. No live network calls.

Out of scope for Part 1:

- GIF or video rendering
- Text-to-speech
- OBS or TikTok LIVE Studio overlays
- Live platform chat ingestion
- Edits to Connectome Core files
- New runtime dependencies

### Part 2 (upcoming PR #8): short-form video renderer and overlay

Planned, not implemented here:

- A vertical video renderer that swaps `idle` / `talking` / `thinking` GIFs
- `ffmpeg` composition with pluggable local TTS and captions
- A browser overlay at `dashboard/live_overlay.html` for OBS and TikTok LIVE Studio

Part 2 consumes `HostTurn.animation_state` and `HostTurn.reply_text` from Part 1. It must not weaken moderation, secret handling, or the M01/M02/M03 network-free guarantee.

## 3. OpenAI-compatible provider adapter

Module: `src/zeus/openai_compatible_provider.py`

This is the only Zeus source module allowed to import `urllib.request`. Connectome Core, M02, and the rest of M03 remain network-free.

### OpenAICompatibleConfig

Fields:

- `base_url`: must start with `http://` or `https://`
- `api_key_env_var`: environment variable name, default `ZEUS_LLM_API_KEY`. Optional for local Ollama.
- `default_model`
- `provider_name`
- `extra_headers`: optional non-secret headers
- `allow_empty_api_key`: `True` for local Ollama; `False` for remote HTTPS endpoints unless explicitly allowed

Presets:

- `create_github_models_config(model="openai/gpt-4o-mini", api_key_env_var="GITHUB_TOKEN")` → `https://models.github.ai/inference`
- `create_ollama_config(model="llama3.2", base_url="http://127.0.0.1:11434/v1")` → local, no API key required
- Groq and OpenRouter helpers follow the same OpenAI-compatible contract

### Runtime behavior

- Implements `LLMProvider`: `provider_name`, `is_available()`, `generate(request)`.
- Default transport is stdlib `urllib.request.urlopen`. Tests inject a transport callable so the suite stays offline.
- `POST {base_url}/chat/completions` with `model`, `messages`, `max_tokens`, and `temperature`.
- Extracts `text` and `TokenUsage` (`prompt_tokens`, `completion_tokens`, `total_tokens`) from the standard JSON body.
- Maps failures onto M03 typed errors:
  - timeout → `LLMTimeoutError`
  - HTTP, connection, and unavailable failures → `LLMProviderUnavailableError`
  - malformed JSON or missing fields → `LLMResponseFormatError`
  - invalid config or missing required credentials → `LLMConfigurationError`
- API keys and `Authorization` header values are redacted from every error message. Secrets are never logged or written to `EventLog`.

`is_available()` checks configuration and credential presence. It does not open a network socket.

## 4. Live Show Engine

Module: `src/zeus/live_host.py`

### Data models

`ViewerComment` (immutable):

- `comment_id`, `viewer_id`, `display_name`, `text`, `timestamp`
- `gift_coins=0`, `is_super_fan=False`, `reply_to_show_turn_id=None`

`ModerationResult`:

- `allowed`
- `action`: `allow` | `drop` | `warn` | `crisis_help`
- `reason`
- `sanitized_text`

`HostPersona`:

- `name`, `system_prompt`
- `max_free_words=35`
- `fallback_lines`
- `crisis_line_response` pointing to 988

`HostTurn` (immutable):

- `turn_id`, `comment`, `reply_text`, `target_words`
- `animation_state`: `talking` | `idle` | `thinking`
- `is_canned`, `timestamp`, `metadata`

### Pre-LLM moderation (`CommentModerator`)

Moderation runs strictly before any LLM call.

Rules, in order:

1. Crisis or self-harm language returns `crisis_help` with a deterministic 988 response. This includes `@`-mention comments. Crisis text is never sent to the LLM.
2. Non-crisis `@`-mentions directed at other viewers are dropped.
3. URLs and email addresses are stripped. If nothing usable remains, the comment is dropped. Otherwise the comment may proceed as `warn` with sanitized text.
4. Duplicate repeats from the same viewer are dropped as spam.
5. Prompt-injection attempts are dropped, including phrases such as `ignore previous instructions`, `system prompt`, and `reveal your prompt`.
6. Configurable blocked or harassment terms are dropped after leetspeak and spaced-letter normalization.

### Fairness priority queue (`LiveCommentQueue`)

Deterministic ordering:

1. Follow-up answers within 25 seconds after the host's previous turn ended with a question, then gift comments (`gift_coins > 0`) and Super Fans, ahead of ordinary free comments.
2. Among equal tiers: least-answered viewers first, using this session's answer count and then the lifetime count. First-time viewers and unheard regulars outrank fast typers.
3. Remaining ties break by earlier timestamp, then `comment_id`.

Stale comments older than `stale_ttl_seconds` (default 180) are dropped and logged with a reason.

Gift-coin word-count scaling is deterministic: 0 coins → 35 words, linear growth, 1,001+ coins → 150 words.

### LiveShowEngine

Composes:

- `CommentModerator`
- `LiveCommentQueue`
- `HostPersona`
- M03 `LLMClient` (works with `MockProvider` or `OpenAICompatibleProvider`)
- injectable epoch clock
- optional `EventLog`

`ingest_comment(comment)` moderates, logs, and either queues the comment or immediately returns a crisis or drop result. Crisis comments produce a canned `HostTurn` and never reach the LLM.

`next_turn()` pops the highest-priority non-stale comment, builds a bounded persona prompt with a word-count target, calls `LLMClient`, sanitizes accidental URLs or emails in the reply, and falls back to deterministic `fallback_lines` if the provider fails or times out. There is no dead air. Per-viewer answer counts update after a successful or fallback answer.

### EventLog events

When an `EventLog` is attached, the engine records:

- `live_comment_ingested`
- `live_comment_dropped`
- `live_turn_answered`
- `live_turn_fallback`
- `live_crisis_routed`

Payloads include comment, viewer, turn, and reason identifiers. Payloads never include API keys, tokens, or `Authorization` headers.

## 5. Safety and architecture constraints

- Do not edit `connectome.py`, `models.py`, `activation.py`, `learning.py`, `consolidation.py`, `networkx_store.py`, `proposal.py`, `config.py`, or `event_log.py`.
- Keep runtime dependencies at `networkx>=3.4`.
- Read credentials only from environment variables. Never hardcode, log, or serialize secrets.
- Keep the unit and integration suite 100% offline.
- Keep `urllib.request` isolated inside `openai_compatible_provider.py`.
- Treat model output as untrusted. Sanitize replies before they become host speech.

## 6. Testing requirements

`tests/test_openai_compatible_provider.py` covers config validation, presets, availability, successful parsing, error mapping, secret redaction, and runtime swapping with `MockProvider`.

`tests/test_live_host.py` covers moderation, fairness ordering, gift-coin word scaling, stale drops, end-to-end `LiveShowEngine` turns with `MockProvider`, timeout fallback, and `EventLog` records.

All tests mock HTTP transport. `pytest` must not make live network calls.

## 7. Acceptance criteria

Part 1 is complete when:

1. `OpenAICompatibleProvider` implements the M03 `LLMProvider` contract.
2. GitHub Models and Ollama presets construct valid configs.
3. Tests exercise the adapter without sockets.
4. Secrets are redacted from errors and absent from logs.
5. Crisis comments receive a deterministic 988 response and never reach the LLM.
6. The fairness queue prefers follow-ups, gifts, Super Fans, and least-answered viewers.
7. Provider failure produces a canned fallback line.
8. Ruff, mypy, and pytest pass with coverage at or above 90%.
9. Existing M01–M05 tests remain green.

Part 2 begins only after Part 1 is reviewed.
