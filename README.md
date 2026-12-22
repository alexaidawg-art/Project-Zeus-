Project Zeus

A deterministic, graph-first cognitive architecture.

Milestone 01: Connectome Core v0.1

The Connectome Core provides a model-independent foundation for representing, activating, learning, and consolidating relationships between knowledge nodes.

Goals

- Typed, weighted graph storage
- Bounded activation propagation
- Reinforcement and decay
- Relationship consolidation
- Persistent JSON storage
- Structured event logging
- Deterministic proposal validation
- Automated test coverage

Architecture

The core is organized into independent components:

Component| Responsibility
"Connectome"| Manages nodes and relationships
"Node" and "Edge"| Define typed knowledge structures
"GraphStore"| Defines the graph persistence interface
"NetworkXStore"| Implements graph storage using NetworkX and JSON
"ActivationEngine"| Performs bounded spreading activation
"LearningEngine"| Handles reinforcement and relationship decay
"ConsolidationEngine"| Strengthens qualifying relationships
"EventLog"| Records ordered system events
"ProposalValidator"| Validates proposed graph changes without applying them
"Config"| Centralizes configurable system parameters

Core design principles

1. Graph-first: Knowledge is represented through nodes and typed relationships.
2. Deterministic: Identical inputs and configurations should produce reproducible results.
3. Bounded activation: Activation propagation is constrained by configured limits.
4. Model-independent: The core does not require an LLM or external AI service.
5. Validation before execution: Proposed changes must pass validation before another component applies them.
6. Separation of responsibilities: Storage, learning, activation, and validation remain distinct components.

Installation

Requirements:

- Python 3.12+
- Git

Clone the repository and install the development dependencies:

git clone https://github.com/alexaidawg-art/Project-Zeus-.git
cd Project-Zeus-
pip install -e ".[dev]"

Running tests

Run the automated test suite:

pytest

Run tests with coverage:

pytest --cov=zeus --cov-report=term-missing --cov-fail-under=90

Run code quality checks:

ruff check .
mypy src/zeus

All required checks must pass before changes are submitted.

Local dashboard

Start the offline demo control center:

python -m zeus.dashboard_server

Then open `http://127.0.0.1:8765/` in a mobile or desktop browser. The server binds to localhost by default and serves `dashboard/index.html`.

Live Host and Video Studio

Part 1 added the OpenAI-compatible provider adapter and `LiveShowEngine`. Part 2 adds a GIF-swapping vertical video renderer and a browser overlay for OBS or TikTok LIVE Studio.

Start the same local server:

python -m zeus.dashboard_server

Then open `http://127.0.0.1:8765/live` as a browser source. Add `?demo=1` for a local preview that does not need chat ingest. The overlay polls `/api/live/state`. Comments can be posted to `/api/live/comment`, and `/api/live/next` advances one moderated host turn.

The dashboard defaults to the offline `MockProvider`. To enable a real live-host
model explicitly, set `ZEUS_LLM_PROVIDER` before starting the dashboard (including
when using `--go-live`). Available presets:

| Provider | Required environment credential | Default model |
| --- | --- | --- |
| `github-models` | `GITHUB_TOKEN` | `openai/gpt-4o-mini` |
| `groq` | `ZEUS_LLM_API_KEY` | `llama-3.1-8b-instant` |
| `openrouter` | `ZEUS_LLM_API_KEY` | `openai/gpt-4o-mini` |
| `ollama` | None; running local Ollama | `llama3.2` |

Set `ZEUS_LLM_MODEL` to override the preset model if needed. For example, with a
locally installed Ollama model and running Ollama server:

```bash
export ZEUS_LLM_PROVIDER=ollama
export ZEUS_LLM_MODEL=llama3.2
python -m zeus.dashboard_server
```

Invalid provider or missing required credential stops startup rather than falling
back to mock replies. Startup checks configuration, not live endpoint availability.
Keep credentials in environment variables, never in source. Hosted providers
may incur usage charges and receive the live-host prompt; choose them explicitly.
Unset both `ZEUS_LLM_PROVIDER` and `ZEUS_LLM_MODEL` to restore the offline demo.

`VideoStudio` can render a 9:16 clip from a script with `MockTTSProvider` at $0. Optional local TTS uses `espeak-ng` or `piper`. `ffmpeg` is required only for the final MP4 encode. Rendered clips attach to Content Studio drafts as assets and never auto-publish.

### Live voice (optional)

The live overlay is silent by default. Enable a local, offline text-to-speech
engine with `ZEUS_LIVE_TTS`: `flite` (FFmpeg built with libflite),
`espeak`, or `espeak-ng`. Explicit voice selection requires the local binary.
No external speech service or API key is needed. For example:

```bash
export ZEUS_LIVE_TTS=flite
python -m zeus.dashboard_server
```

Open `/live` in the browser or OBS browser source. With a queued turn, the
overlay plays the generated WAV once and shows the talking GIF for the measured
speech duration plus a polling allowance. If browser autoplay is blocked, click
**Enable voice** while a reply is talking. In OBS, enable browser-source audio
in the mixer and verify sound on a local recording before broadcasting. Audio
synthesis errors keep the caption visible and are exposed in the live state
without printing model text or raw subprocess errors. Only the latest WAV is
held in memory; it is replaced on the next reply or cleared on stop.
Unset `ZEUS_LIVE_TTS` to disable voice.

### Scheduled educational shows (opt-in)

Set `ZEUS_LIVE_PROGRAM=1` to turn the reactive chat host into a teacher-style
show. Zeus chooses a reviewed daily topic by the configured
`ZEUS_SHOW_TIMEZONE` (default UTC), explains one bounded point, then checks the
moderated queue. At most one ordinary viewer reply is taken between points;
when the lesson is finished Zeus returns to chat-only mode instead of inventing
new facts to fill dead air. A crisis response takes priority at the next
speaking boundary. The original chat-only behavior remains the default.

Topic cards cover Mars exploration, deep oceans, future energy,
exoplanets and game design. Scientific source links live in
`src/zeus/live_program.py`. The model can choose its wording but is prompted to
stick to the reviewed fact, be respectful to guests, and use gentle
self-directed or topic-directed humor rather than insulting anyone. The
moderation filter and safe fallback are not a guarantee against every unsafe
or inaccurate output, so review a rehearsal before actual public use.

The overlay also shows **Community points**, a fictional counter (not money,
prizes, or a promise of rewards). It increments once per accepted unique
TikTok gift event by normalized coin count; manually injected dashboard
comments do not change it. The score is local to the current process and
resets when the host restarts. It is not a platform balance.

To automate start and stop of the local show runner during chosen daily
windows, see [private live scheduling](docs/LIVE-SCHEDULE.md). The timer is
disabled until configured, never launches OBS or a public broadcast, and
does not restart a manually stopped show in the same window.

### Private rehearsal, without a platform account

Run the server without a TikTok username (unset `ZEUS_TIKTOK_USERNAME`).
Use `--go-live` for automatic local pacing, or start without it and manually
advance each turn. Neither mode broadcasts video. With the overlay open,
inject a synthetic viewer message:

```bash
curl -X POST http://127.0.0.1:8765/api/live/comment \
  -H 'Content-Type: application/json' \
  -d '{"display_name":"Rehearsal","text":"What should we build tonight?"}'
```

With manual pacing, POST `/api/live/next` twice, waiting between calls to
observe thinking, talking, and idle. With automatic pacing, wait for the runner.
Check that `/api/live/state` has no sidecar running, the GIF changes for each
state, the reply is not a fallback, and voice (if enabled) is audible.
Stop the local runner with `POST /api/live/stop` or Ctrl+C.
This verifies the local host only, not TikTok credentials, OBS output to a
real stream, platform integration, or persistent hosting.

Connecting YouTube Live & TikTok LIVE

The chat bridge in `src/zeus/chat_bridge.py` normalizes platform events into `LiveShowEngine` comments. Tests stay offline by injecting a transport callable. Runtime credentials come only from environment variables.

YouTube Live Chat:

```
export YOUTUBE_API_KEY=your-youtube-data-api-key
python -m zeus.chat_bridge --video-id YOUR_VIDEO_ID --max-iterations 3
```

You can pass `--live-chat-id` instead of `--video-id`. The adapter sends the API key in the `X-Goog-Api-Key` header and never writes it into request URLs or error text.

TikTok LIVE uses a local sidecar that POSTs events to the dashboard. TikTokLive 7-style event IDs and timestamps are preserved, and in-progress gift streaks are skipped. The optional `TikTokLive` package is installed only by the operator; it is not a Zeus runtime dependency.

One-command Go-Live with automatic TikTok comment and gift forwarding:

```
pip install TikTokLive
export ZEUS_BRIDGE_TOKEN=choose-a-long-random-token
python -m zeus.dashboard_server --go-live --tiktok-user YOUR_HANDLE
```

`--tiktok-user` may be omitted when `ZEUS_TIKTOK_USERNAME` is set. The dashboard starts `scripts/tiktok_sidecar.py` as a supervised child process, Zeus answers queued comments on his own pacing, and `/live` swaps `idle.gif`, `thinking.gif`, and `talking.gif` from `/api/live/state`. Stop with `POST /api/live/stop` or Ctrl+C.

You can also start the sidecar yourself:

```
python scripts/tiktok_sidecar.py --username YOUR_HANDLE
```

If `TikTokLive` is not installed, the sidecar exits with: `Install optional TikTok listener with: pip install TikTokLive`.

Manual ingest remains available:

```
export ZEUS_BRIDGE_TOKEN=choose-a-long-random-token
curl -X POST http://127.0.0.1:8765/api/live/bridge/tiktok \
  -H "Content-Type: application/json" \
  -H "X-Zeus-Bridge-Token: choose-a-long-random-token" \
  -d '{"event":"comment","msgId":"1","comment":"Hello Zeus","user":{"uniqueId":"ada","nickname":"Ada"}}'
```

`GET /api/live/bridge/status` reports ingest counters and whether a token is required. It never returns the token. On localhost the token is optional until `ZEUS_BRIDGE_TOKEN` is set. `POST /api/live/go-live`, `GET /api/live/runner/status`, and `POST /api/live/stop` control the automatic show runner.

Custom host GIFs:

Drop `idle.gif`, `talking.gif`, and `thinking.gif` into `dashboard/assets/`. The overlay loads `/assets/idle.gif` by default. You can also point the browser source at safe relative paths:

`http://127.0.0.1:8765/live?idle_gif=/assets/idle.gif&talking_gif=/assets/talking.gif&thinking_gif=/assets/thinking.gif`

Content Studio

Milestone 05 adds a controlled content workspace. Drafts stay separate from published snapshots, and publication requires explicit M02 approval plus an explicit publish step. Optional draft generation can use the offline M03 `MockProvider`.

Persistence

The persistence layer uses a versioned JSON representation of the graph.

"NetworkXStore" provides:

- Graph serialization and restoration
- Persistence format version validation
- Invalid data rejection
- Atomic file replacement during saves
- Protection against partially written save files

The "GraphStore" protocol keeps the Connectome independent of its concrete storage implementation.

Proposal validation

"ProposalValidator" supports three operation types:

- "create_node"
- "create_edge"
- "update_edge_weight"

Proposals are checked for required fields, supported operations, valid data, existing relationships, duplicate nodes and edges, and configured weight limits.

Unexpected fields are rejected.

Important: Validation does not mutate the Connectome. It determines whether a proposal is acceptable. Applying an approved proposal is a separate responsibility.

Development Rules

- Python 3.12+
- Model-independent core
- No LLM dependency in the core
- Tests must pass before changes are proposed
- One milestone at a time
- Changes must remain within approved scope
- No unapproved external integrations

Agent Protocol

Agents must inspect project instructions before working.

Only approved tasks may be executed.

Changes must be tested and submitted through pull requests.

Agents must not expand milestone scope without approval.

Milestone 01 Scope Boundaries

Milestone 01 focuses exclusively on the deterministic Connectome Core.

The following are outside the scope of v0.1:

- LLM integration
- Autonomous agent execution
- Shopify integration
- External API dependencies
- User interfaces and dashboards
- Cloud orchestration

These may be considered in future milestones after the core is reviewed and approved.

Project Status

Current milestone: Connectome Core v0.1

Latest reported CI results:

- 227 tests passed
- 99.08% total test coverage
- Ruff checks passed
- Mypy checks passed
- GitHub Actions checks green

Final milestone completion remains subject to architecture review, documentation review, and pull request approval.

Reproducible Benchmarks

Project Zeus includes a standalone benchmark for bounded activation propagation and relationship learning.

Run the benchmark from the repository root after installing the project:

pip install -e .
python benchmarks/benchmark_core.py

To save the results as JSON:

python benchmarks/benchmark_core.py --output benchmarks/results.json

Methodology

- Uses a fixed random seed and deterministic graph construction.
- Builds a graph containing 300 nodes and 1,200 directed relationships.
- Performs warm-up rounds before collecting measurements.
- Reports average, median, minimum, and maximum execution times.
- Records Python, platform, and NetworkX environment information.
- Rebuilds learning fixtures outside the timed section to prevent weight changes from contaminating subsequent measurements.

Benchmark timings are informational and are not CI pass/fail criteria. Results depend on the machine and runtime environment.