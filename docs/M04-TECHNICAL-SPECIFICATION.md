Project Zeus: M04 Technical Specification

Milestone: Mobile-Friendly Zeus Dashboard
Version: 0.2
Status: Proposed for approval
Dependency: Connectome Core v0.1, Agent and Task Execution Core (M02), and Replaceable LLM Interface (M03)

1. Objective

Provide a simple phone-accessible control center for inspecting Zeus agents, tasks, execution history, system activity, and non-sensitive configuration.

The dashboard is a presentation and authorization surface only. It reads existing M02 and M03 state and forwards human approval or rejection decisions to the existing ApprovalManager. It must not execute tasks, mutate the Connectome, or bypass backend validation.

2. Scope and non-goals

In scope:

- A written M04 implementation specification.
- A deterministic DashboardService that serializes inspectable state without sockets.
- A localhost-bound DashboardServer using the Python standard library.
- A mobile-first dashboard/index.html control center with zero external CDN, font, or script requests.
- Guarded approve and reject actions that delegate to ApprovalManager and, when requested, TaskQueue.
- Explicit allowlist sanitization of configuration and secret-like payload keys.
- An offline demo factory that seeds Zeus and Merchant agents with sample tasks and events.
- Automated unit and loopback HTTP tests.

Out of scope:

- Public user accounts, remote authentication, and internet exposure.
- Complex analytics, charts, or unnecessary visual features.
- Direct task execution, handler registration, or Connectome mutation from the dashboard.
- Real LLM provider credentials, Shopify access, content publishing, or cloud scheduling.
- New runtime dependencies.

3. Core components

DashboardService

Pure, deterministic state service responsible for:

- Holding registered Agent identities, ApprovalManager, TaskQueue, TaskExecutor, EventLog, tracked tasks, and sanitized Config / LLMConfig summaries.
- Returning JSON-serializable dictionaries for overview, agents, tasks, history, activity, and configuration.
- Tracking tasks independently of TaskQueue, because the queue stores only approved work.
- Delegating approve and reject decisions to ApprovalManager.
- Optionally enqueueing an approved task only when the assigned agent is registered and authorized.

DashboardServer

Local HTTP adapter responsible for:

- Binding to 127.0.0.1 by default.
- Serving dashboard/index.html at / and /index.html.
- Exposing the JSON API contract defined in this specification.
- Enforcing request-size, JSON, method, and status-code rules.
- Serializing concurrent requests through a service lock because M02 components are not thread-safe.

dashboard/index.html

Mobile-first control center responsible for:

- Rendering overview, task, agent, history, activity, and configuration views.
- Presenting Approve and Reject controls only for AWAITING_APPROVAL tasks.
- Using textContent and safe DOM construction for all untrusted strings.
- Showing a connection banner when opened without the local server.

create_demo_dashboard_service()

Offline factory that builds a realistic Zeus and Merchant control center with awaiting-approval, queued, completed, failed, and rejected sample tasks plus EventLog activity.

4. Backend state and API contract

DashboardService read methods:

- get_overview() returns summary counts for agents, awaiting approval, queued, completed, failed, rejected, and recent errors.
- list_agents() returns agent ID, name, allowed task types, and per-status task counts.
- list_tasks(status=None) returns tracked tasks, optionally filtered by TaskStatus value.
- get_task(task_id) returns full task details, approval record, result, structured error record, retry count, and queue claim state.
- get_execution_history() returns completed, failed, and rejected tasks with results and structured error records.
- get_activity(limit=50, errors_only=False) returns recent EventLog entries and system error visibility.
- get_config() returns an allowlisted Connectome Config summary and an allowlisted LLM provider/model summary.

DashboardService write methods:

- approve_task(task_id, approver, reason=None, enqueue=True)
- reject_task(task_id, reviewer, reason)

HTTP endpoints:

- GET /
- GET /index.html
- GET /api/overview
- GET /api/agents
- GET /api/tasks
- GET /api/tasks?status=<status>
- GET /api/tasks/<task_id>
- GET /api/history
- GET /api/activity
- GET /api/activity?errors_only=true&limit=<n>
- GET /api/config
- POST /api/tasks/<task_id>/approve
- POST /api/tasks/<task_id>/reject

Approve request body:

- approver: required non-empty string
- reason: optional string
- enqueue: optional boolean, default true

Reject request body:

- reviewer: required non-empty string
- reason: required non-empty string

HTTP status mapping:

- 200: successful read or decision
- 400: invalid JSON, invalid query, empty actor, missing reject reason, or oversized body
- 404: unknown path or unknown task ID
- 405: unsupported HTTP method
- 409: task is not awaiting approval, already decided, or assigned agent is unregistered or unauthorized

API responses must include Cache-Control: no-store.

5. Approval, rejection, and non-bypass guarantees

The dashboard cannot skip M02 authorization.

Approve flow:

1. Reject unknown task IDs.
2. Reject empty approver values.
3. Require TaskStatus.AWAITING_APPROVAL.
4. If enqueue is true, require a registered assigned agent that can handle the task type.
5. Delegate the decision to ApprovalManager.approve().
6. If enqueue is true, delegate queue insertion to TaskQueue.enqueue().

Reject flow:

1. Reject unknown task IDs.
2. Reject empty reviewer values and empty reasons.
3. Require TaskStatus.AWAITING_APPROVAL.
4. Delegate the decision to ApprovalManager.reject().

Non-bypass rules:

- Pending, validating, approved, running, completed, failed, and rejected tasks cannot be approved or rejected through the dashboard.
- The dashboard must not call Task.transition() directly.
- The dashboard must not execute handlers or claim queued tasks.
- Unauthorized or unregistered agents cannot receive newly approved work through the dashboard enqueue path.
- ApprovalManager and TaskQueue remain the source of truth for lifecycle and queue eligibility.
- Dashboard reads and writes must not mutate Connectome nodes, edges, or event history.

6. Secret redaction and configuration allowlist

No credentials, secrets, or privileged API keys may be serialized to the browser.

get_config() must emit only these Connectome fields:

- k
- activation_decay
- threshold
- horizon
- learning_rate
- reinforcement_factor
- initial_weight
- max_weight
- decay_factor
- decay_period_days
- prune_threshold
- consolidation_interval
- consolidation_weight
- consolidation_strength

get_config() must emit only these LLM fields:

- provider_name
- model_name
- max_tokens
- temperature
- timeout_seconds
- max_prompt_chars
- max_response_chars

Any other configuration object, environment mapping, or extra field is excluded.

Task input_data, results, error records, and EventLog payloads are recursively sanitized. Dictionary keys whose names contain secret-like fragments are replaced with the literal value "[redacted]". Secret-like fragments include:

- secret
- token
- password
- credential
- api_key
- apikey
- authorization
- private_key
- access_key

Sanitization is defense in depth. Configuration display still uses an explicit allowlist rather than a denylist.

7. Mobile-first UI architecture

The control center lives at dashboard/index.html. DashboardServer serves that file at / and /index.html so the repository root stays free of UI assets.

Layout rules:

- Design first for 360px to 430px phone widths, then scale to tablet and desktop.
- Use a dark theme and touch targets of at least 44px.
- Keep all HTML, CSS, and JavaScript in the single file.
- Make no external network requests for fonts, scripts, styles, or images.

Views:

- Overview / Queue: status summary pills, pending approvals highlighted at the top, and a filterable task list.
- Task detail drawer: payload, assigned agent, status, approval record, execution result, structured error details, and Approve / Reject controls for eligible tasks only.
- Agents: Zeus and Merchant cards with permissions and task counts.
- History and Activity: completed, failed, and rejected execution history plus the system activity log with an Errors Only toggle.
- Config: read-only Connectome and LLM summaries with no secrets.

Offline behavior:

If index.html is opened without the local server, the page must remain usable as a static shell and display a clear connection banner instead of throwing uncaught errors.

8. Server security and validation boundaries

- Default bind address is 127.0.0.1.
- Port 0 is supported so tests can use an ephemeral loopback port.
- POST bodies require a valid Content-Length within a fixed maximum.
- POST bodies must be JSON objects.
- Task identifiers and query parameters are validated before service calls.
- Untrusted strings are never interpolated into HTML through unescaped innerHTML.
- The server does not expose filesystem paths other than the dashboard HTML document.
- Demo and production responses must not include API keys, tokens, or credential fields.

9. Event logging and observability

DashboardService reads the existing EventLog public API. It does not replace M02 or M03 event recording.

When ApprovalManager or TaskQueue record lifecycle events during approve or reject, those events become visible through get_activity() and GET /api/activity.

Error visibility includes failed tasks and error-class events such as:

- task_failed
- task_rejected
- task_rejected_by_approval
- llm_request_failed
- llm_proposal_rejected

10. Testing requirements

Tests must cover:

- Every DashboardService read method.
- Status filtering and unknown-status rejection.
- Task detail, history, and structured error records.
- Activity limits and errors-only filtering.
- Configuration allowlisting and secret-like key redaction.
- Approve and reject success paths.
- Non-bypass rejection of pending, approved, completed, failed, and already rejected tasks.
- Empty actor rejection.
- Unauthorized or unregistered agent rejection on enqueue.
- Connectome non-mutation after dashboard reads and writes.
- Live loopback serving of dashboard/index.html with a mobile viewport declaration.
- All GET /api/* endpoints.
- POST approve and reject status codes 200, 400, 404, and 409.
- Invalid JSON, oversized bodies, and unsupported methods.
- Existing M01, M02, and M03 regression tests.

All tests must run offline on 127.0.0.1.

11. Architecture constraints

- Preserve the existing Connectome Core. Do not edit connectome.py, models.py, activation.py, learning.py, consolidation.py, networkx_store.py, proposal.py, config.py, or event_log.py.
- Use ApprovalManager, TaskQueue, TaskExecutor, Agent, Task, EventLog, Config, and LLMConfig only through their existing public APIs.
- Keep runtime dependencies limited to networkx>=3.4.
- Use Python standard-library http.server, json, urllib.parse, and pathlib for the local backend.
- Use vanilla HTML, CSS, and JavaScript with zero CDN dependencies.
- Keep the Connectome Core independent of LLM providers and of the dashboard.
- Do not commit credentials or secrets.

12. Acceptance criteria

M04 is complete when:

1. The interface works on a mobile browser.
2. The user can inspect tasks and their statuses.
3. The user can approve or reject eligible proposals.
4. The user can inspect execution results and failures.
5. The dashboard cannot bypass backend validation or permission checks.
6. No credentials or privileged API keys are exposed to the browser.
7. Agent status, execution history, system activity, and configuration are inspectable.
8. The local server binds to localhost by default and serves dashboard/index.html.
9. Automated tests cover all critical paths.
10. Ruff, mypy, and pytest pass.
11. Coverage remains at least 90 percent.
12. Existing M01, M02, and M03 functionality remains intact.

13. Implementation policy

M04 will be implemented as a deterministic dashboard state service, a localhost HTTP adapter, and a mobile-first static control center.

No M05 content-studio work begins until M04 is complete and approved.

---

End of M04 Technical Specification
