Project Zeus: M03 Technical Specification

Milestone: Replaceable LLM Interface
Version: 0.2
Status: Proposed for approval
Dependency: Connectome Core v0.1 and Agent and Task Execution Core (M02)

1. Objective

Create a provider-independent language-model interface that allows Zeus agents to request reasoning output without coupling the Connectome Core or the M02 execution layer to any single provider.

Language-model responses are untrusted data. Deterministic code parses structured output, validates graph proposals through the existing ProposalValidator, and records inspectable results. Model output must never mutate the Connectome.

2. Scope and non-goals

In scope:

- Provider-independent request, response, and usage models.
- Explicit model and usage configuration.
- A typed provider adapter contract.
- A deterministic offline MockProvider.
- Structured-output parsing and ProposalValidator compatibility.
- Error, timeout, and unavailable-provider handling.
- Optional EventLog observability for LLM lifecycle events.
- Integration with the existing M02 task execution path.

Out of scope:

- Real provider adapters, API credentials, and network calls.
- Unbounded model calls or unrestricted autonomous execution.
- Direct Connectome mutation from model output.
- Mandatory paid inference.
- Dashboard, Shopify, content, or scheduling work.

3. Core components

LLMConfig

Holds explicit, bounded model and usage settings.

Required fields:

- provider_name
- model_name
- max_tokens
- temperature
- timeout_seconds
- max_prompt_chars
- max_response_chars

All fields are validated on construction. Empty names, non-finite numbers, non-positive limits, and values above the configured hard ceilings are rejected.

LLMRequest

Represents one bounded generation request.

Required fields:

- request_id
- prompt
- model

Optional fields:

- max_tokens
- temperature
- expected_json
- expected_schema
- metadata

Prompts and model names must be non-empty. Request identifiers must be non-empty. Metadata must be a dictionary.

LLMResponse

Represents one provider response treated as untrusted data.

Required fields:

- request_id
- provider_name
- model
- text
- usage
- latency_seconds

TokenUsage

Records prompt, completion, and total token counts. Counts must be non-negative integers, and total_tokens must equal the sum of prompt and completion tokens.

LLMProvider

Defines the adapter contract that every provider must implement:

- provider_name
- is_available()
- generate(request) -> LLMResponse

Future adapters may be added without modifying Connectome Core or agent identity logic.

LLMClient

Provider-switching facade responsible for:

- Enforcing LLMConfig bounds.
- Checking provider availability.
- Enforcing timeouts with an injectable monotonic clock.
- Registering and switching providers at runtime.
- Optionally recording LLM lifecycle events.

MockProvider

Deterministic offline adapter used for all M03 tests. It supports scripted, mapped, and callable responses, simulated latency, unavailability, timeouts, provider errors, and call-history inspection. It performs no network access.

Structured proposal bridge

Treats LLMResponse.text as untrusted input, parses JSON strictly, and validates every generated graph proposal through ProposalValidator against a read-only Connectome inspection.

4. Request lifecycle

1. Caller constructs a validated LLMRequest.
2. LLMClient checks that a provider is registered and available.
3. LLMClient enforces prompt, model, token, and temperature bounds.
4. LLMClient records llm_request_started when an EventLog is attached.
5. The active provider generates a response.
6. LLMClient measures elapsed time with the injected clock.
7. Timeouts, unavailability, and provider failures are recorded and raised.
8. Successful responses are checked for identity, usage, and size bounds.
9. Callers that need graph changes parse the response as structured output.
10. Each proposal is validated without applying it to the Connectome.

5. Error hierarchy

All LLM failures use a typed hierarchy:

- LLMError: base class for LLM interface failures.
- LLMConfigurationError: invalid configuration, registration, or switching.
- LLMProviderUnavailableError: provider missing or reporting unavailable.
- LLMTimeoutError: generation exceeded the configured timeout.
- LLMResponseFormatError: response identity, size, usage, or JSON structure is invalid.
- LLMProposalValidationError: one or more parsed proposals failed ProposalValidator when strict acceptance is required.

Failures must remain inspectable. A failed generation must not report success.

6. Timeout and availability rules

- Timeouts are measured with an injectable monotonic clock.
- Tests must not depend on wall-clock sleeps.
- A provider that reports unavailable must fail before generation.
- Simulated MockProvider latency advances the shared clock.
- Elapsed time greater than timeout_seconds raises LLMTimeoutError.
- Unavailable providers raise LLMProviderUnavailableError.

7. Untrusted structured output

All response text is untrusted.

The parser must reject:

- Non-JSON text.
- Malformed JSON.
- JSON values that are not an object or a list.
- Empty proposal lists.
- List items that are not objects.
- Raw non-proposal text.

A JSON object is treated as one proposal. A JSON list is treated as an ordered list of proposals.

When expected_json is true, the client rejects responses that are not valid JSON objects or lists.

When expected_schema is supplied, the parser checks the declared type and required keys. Schema checks do not replace ProposalValidator.

8. ProposalValidator compatibility

Parsed proposals are validated only through the existing ProposalValidator public API.

Supported operations remain:

- create_node
- create_edge
- update_edge_weight

Validation must:

- Inspect the Connectome without mutating nodes, edges, or event history.
- Distinguish accepted proposals from rejected proposals.
- Preserve the validator rejection reason for each invalid proposal.
- Leave application of accepted proposals to a later authorized step.

Unknown operations, missing fields, unexpected fields, duplicate nodes or edges, missing endpoints, and invalid weights are rejected.

9. MockProvider behavior

MockProvider must:

- Implement LLMProvider.
- Remain fully offline.
- Return deterministic responses for identical inputs and scripts.
- Support a constant response, a response map, a response sequence, or a callable.
- Record every generate() call for later inspection.
- Simulate latency by advancing an injected clock.
- Simulate unavailability, timeouts, and provider errors.

No API keys, environment secrets, or live network code may be added.

10. Event logging

When an EventLog is attached, the LLM layer may record:

- llm_provider_registered
- llm_provider_switched
- llm_request_started
- llm_request_completed
- llm_request_failed
- llm_output_parsed
- llm_proposal_accepted
- llm_proposal_rejected

Events should include request, provider, model, and task identifiers when those values are available.

11. M02 integration

A registered TaskExecutor handler may:

- Read a prompt from task input_data.
- Call LLMClient with MockProvider.
- Parse and validate structured proposals.
- Return inspectable accepted and rejected proposal results.

The handler must not mutate the Connectome. Task approval, queueing, execution limits, and lifecycle events remain the responsibility of the existing M02 components.

12. Testing requirements

Tests must cover:

- LLMConfig validation and hard ceilings.
- LLMRequest, LLMResponse, and TokenUsage validation.
- Exception, timeout, and unavailable-provider handling.
- Provider registration and runtime switching.
- MockProvider scripts, maps, callables, latency, and call history.
- Structured-output acceptance and rejection.
- ProposalValidator acceptance and rejection without Connectome mutation.
- M02 end-to-end execution of a mock-LLM proposal handler.
- Existing M01 and M02 regression tests.

All tests must run offline.

13. Architecture constraints

- Preserve the existing Connectome Core. Do not edit connectome.py, models.py, activation.py, learning.py, consolidation.py, networkx_store.py, proposal.py, config.py, or event_log.py.
- Use ProposalValidator and EventLog only through their existing public APIs.
- Do not introduce LLM SDKs, HTTP clients, or other runtime dependencies.
- Keep runtime dependencies limited to networkx>=3.4.
- Do not commit credentials or secrets.
- Keep reasoning, validation, and execution separate.

14. Acceptance criteria

M03 is complete when:

1. Agents can switch providers without modifying the Connectome Core.
2. Model responses are treated as untrusted proposals.
3. Invalid or malformed responses are rejected.
4. Model output cannot directly mutate the Connectome.
5. Mock-provider tests run without network access.
6. Timeouts and unavailable providers fail safely and predictably.
7. Structured proposals are checked by ProposalValidator.
8. Optional EventLog records make LLM activity inspectable.
9. Automated tests cover all critical paths.
10. Ruff, mypy, and pytest pass.
11. Coverage remains at least 90 percent.
12. Existing M01 and M02 functionality remains intact.
13. API credentials are never committed to GitHub.
14. Any real provider connection requires separate cost and credential approval.

15. Implementation policy

M03 will be implemented as a provider-independent interface, an offline mock adapter, and a non-mutating proposal bridge.

No real provider adapter, credential flow, or paid inference path is introduced in this milestone.

No M04 dashboard work begins until M03 is complete and approved.

---

End of M03 Technical Specification
