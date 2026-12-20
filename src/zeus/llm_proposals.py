"""Parse untrusted LLM output and validate proposals without mutating graphs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from zeus.connectome import Connectome
from zeus.event_log import EventLog
from zeus.llm_interface import (
    LLMClient,
    LLMProposalValidationError,
    LLMRequest,
    LLMResponse,
    LLMResponseFormatError,
    parse_json_value,
    record_llm_event,
    require_event_log,
)
from zeus.proposal import ProposalValidator
from zeus.task import Task

LLM_OUTPUT_PARSED = "llm_output_parsed"
LLM_PROPOSAL_ACCEPTED = "llm_proposal_accepted"
LLM_PROPOSAL_REJECTED = "llm_proposal_rejected"

TaskHandler = Callable[[Task], Any]


@dataclass(frozen=True)
class ValidatedProposal:
    """Inspectable result of validating one untrusted proposal."""

    index: int
    proposal: dict[str, Any]
    accepted: bool
    reason: str | None

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise TypeError("index must be an integer")
        if self.index < 0:
            raise ValueError("index must be non-negative")
        if not isinstance(self.proposal, dict):
            raise TypeError("proposal must be a dictionary")
        if not isinstance(self.accepted, bool):
            raise TypeError("accepted must be a boolean")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("reason must be a string or None")
        object.__setattr__(self, "proposal", dict(self.proposal))


@dataclass(frozen=True)
class StructuredProposalBatch:
    """Accepted and rejected proposals parsed from one LLM response."""

    request_id: str
    provider_name: str
    model: str
    proposals: tuple[ValidatedProposal, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if (
            not isinstance(self.provider_name, str)
            or not self.provider_name.strip()
        ):
            raise ValueError("provider_name must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.proposals, tuple):
            raise TypeError("proposals must be a tuple")
        for item in self.proposals:
            if not isinstance(item, ValidatedProposal):
                raise TypeError(
                    "proposals must contain ValidatedProposal values"
                )

    @property
    def accepted(self) -> tuple[ValidatedProposal, ...]:
        """Return proposals that passed ProposalValidator."""
        return tuple(item for item in self.proposals if item.accepted)

    @property
    def rejected(self) -> tuple[ValidatedProposal, ...]:
        """Return proposals that failed ProposalValidator."""
        return tuple(item for item in self.proposals if not item.accepted)

    @property
    def all_accepted(self) -> bool:
        """Return whether every parsed proposal was accepted."""
        return bool(self.proposals) and all(
            item.accepted for item in self.proposals
        )

    def as_result(self) -> dict[str, Any]:
        """Return a JSON-serializable inspection payload."""
        return {
            "request_id": self.request_id,
            "provider_name": self.provider_name,
            "model": self.model,
            "accepted": [
                {
                    "index": item.index,
                    "proposal": dict(item.proposal),
                    "reason": item.reason,
                }
                for item in self.accepted
            ],
            "rejected": [
                {
                    "index": item.index,
                    "proposal": dict(item.proposal),
                    "reason": item.reason,
                }
                for item in self.rejected
            ],
        }


def parse_structured_output(
    text: str,
    expected_schema: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Parse untrusted response text into proposal dictionaries."""
    payload = parse_json_value(text)
    _apply_schema(payload, expected_schema)

    proposals: tuple[dict[str, Any], ...]
    if isinstance(payload, dict):
        proposals = (dict(payload),)
    elif isinstance(payload, list):
        if not payload:
            raise LLMResponseFormatError(
                "proposal list must not be empty"
            )
        items: list[dict[str, Any]] = []
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise LLMResponseFormatError(
                    f"proposal list item {index} must be an object"
                )
            items.append(dict(item))
        proposals = tuple(items)
    else:
        raise LLMResponseFormatError(
            "structured output must be a JSON object or list"
        )

    for index, proposal in enumerate(proposals):
        if "operation" not in proposal:
            raise LLMResponseFormatError(
                f"proposal {index} is missing required field: operation"
            )
        if not isinstance(proposal["operation"], str):
            raise LLMResponseFormatError(
                f"proposal {index} operation must be a string"
            )
    return proposals


def validate_response_proposals(
    response: LLMResponse,
    connectome: Connectome,
    validator: ProposalValidator,
    *,
    event_log: EventLog | None = None,
    require_all_valid: bool = False,
    expected_schema: dict[str, Any] | None = None,
) -> StructuredProposalBatch:
    """Validate every parsed proposal without mutating the Connectome."""
    if not isinstance(response, LLMResponse):
        raise TypeError("response must be an LLMResponse")
    if not isinstance(connectome, Connectome):
        raise TypeError("connectome must be a Connectome")
    if not isinstance(validator, ProposalValidator):
        raise TypeError("validator must be a ProposalValidator")
    if not isinstance(require_all_valid, bool):
        raise TypeError("require_all_valid must be a boolean")

    log = require_event_log(event_log)
    schema = (
        expected_schema
        if expected_schema is not None
        else response_schema(response)
    )
    parsed = parse_structured_output(response.text, schema)
    record_llm_event(
        log,
        LLM_OUTPUT_PARSED,
        {
            "request_id": response.request_id,
            "provider_name": response.provider_name,
            "model": response.model,
            "proposal_count": len(parsed),
        },
    )

    results: list[ValidatedProposal] = []
    for index, proposal in enumerate(parsed):
        try:
            validator.validate(connectome, proposal)
        except (TypeError, ValueError) as exc:
            result = ValidatedProposal(
                index=index,
                proposal=proposal,
                accepted=False,
                reason=str(exc),
            )
            record_llm_event(
                log,
                LLM_PROPOSAL_REJECTED,
                {
                    "request_id": response.request_id,
                    "index": index,
                    "operation": proposal.get("operation"),
                    "reason": result.reason,
                },
            )
        else:
            result = ValidatedProposal(
                index=index,
                proposal=proposal,
                accepted=True,
                reason=None,
            )
            record_llm_event(
                log,
                LLM_PROPOSAL_ACCEPTED,
                {
                    "request_id": response.request_id,
                    "index": index,
                    "operation": proposal.get("operation"),
                },
            )
        results.append(result)

    batch = StructuredProposalBatch(
        request_id=response.request_id,
        provider_name=response.provider_name,
        model=response.model,
        proposals=tuple(results),
    )
    if require_all_valid and not batch.all_accepted:
        reasons = "; ".join(
            item.reason or "proposal rejected" for item in batch.rejected
        )
        raise LLMProposalValidationError(reasons)
    return batch


def response_schema(response: LLMResponse) -> dict[str, Any] | None:
    """Return an optional schema stored on response metadata."""
    schema = response.metadata.get("expected_schema")
    if schema is None:
        return None
    if not isinstance(schema, dict):
        raise LLMResponseFormatError(
            "response metadata expected_schema must be a dictionary"
        )
    return dict(schema)


def create_proposal_task_handler(
    client: LLMClient,
    connectome: Connectome,
    validator: ProposalValidator,
    event_log: EventLog | None = None,
) -> TaskHandler:
    """Return a TaskExecutor handler that proposes validated graph changes.

    The handler calls the replaceable LLM client, treats the response as
    untrusted structured output, and returns inspectable proposal results.
    It never mutates the Connectome.
    """
    if not isinstance(client, LLMClient):
        raise TypeError("client must be an LLMClient")
    if not isinstance(connectome, Connectome):
        raise TypeError("connectome must be a Connectome")
    if not isinstance(validator, ProposalValidator):
        raise TypeError("validator must be a ProposalValidator")
    log = require_event_log(event_log)

    def handler(task: Task) -> dict[str, Any]:
        if not isinstance(task, Task):
            raise TypeError("task must be a Task")
        prompt = task.input_data.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("task input_data.prompt must be a non-empty string")

        request_id = task.input_data.get("request_id", task.task_id)
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError(
                "task input_data.request_id must be a non-empty string"
            )

        expected_json = task.input_data.get("expected_json", True)
        if not isinstance(expected_json, bool):
            raise TypeError("task input_data.expected_json must be a boolean")

        expected_schema = task.input_data.get("expected_schema")
        if expected_schema is not None and not isinstance(
            expected_schema, dict
        ):
            raise TypeError(
                "task input_data.expected_schema must be a dictionary"
            )

        request = LLMRequest(
            request_id=request_id,
            prompt=prompt,
            model=client.config.model_name,
            max_tokens=client.config.max_tokens,
            temperature=client.config.temperature,
            expected_json=expected_json,
            expected_schema=expected_schema,
            metadata={"task_id": task.task_id},
        )
        response = client.generate(request)
        batch = validate_response_proposals(
            response,
            connectome,
            validator,
            event_log=log if log is not None else client.event_log,
            expected_schema=expected_schema,
        )
        result = batch.as_result()
        result["task_id"] = task.task_id
        result["connectome_mutated"] = False
        return result

    return handler


def _apply_schema(
    payload: Any,
    schema: dict[str, Any] | None,
) -> None:
    if schema is None:
        return
    if not isinstance(schema, dict):
        raise LLMResponseFormatError(
            "expected_schema must be a dictionary"
        )

    declared_type = schema.get("type")
    if declared_type is not None:
        if declared_type not in {"object", "array"}:
            raise LLMResponseFormatError(
                "expected_schema type must be object or array"
            )
        if declared_type == "object" and not isinstance(payload, dict):
            raise LLMResponseFormatError(
                "structured output does not match expected object schema"
            )
        if declared_type == "array" and not isinstance(payload, list):
            raise LLMResponseFormatError(
                "structured output does not match expected array schema"
            )

    required = schema.get("required")
    if required is None:
        return
    if not isinstance(required, list) or not all(
        isinstance(item, str) and item.strip() for item in required
    ):
        raise LLMResponseFormatError(
            "expected_schema required must be a list of non-empty strings"
        )

    targets: list[dict[str, Any]]
    if isinstance(payload, dict):
        targets = [payload]
    elif isinstance(payload, list):
        targets = []
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise LLMResponseFormatError(
                    f"proposal list item {index} must be an object"
                )
            targets.append(item)
    else:
        raise LLMResponseFormatError(
            "structured output must be a JSON object or list"
        )

    for target in targets:
        missing = [key for key in required if key not in target]
        if missing:
            raise LLMResponseFormatError(
                "structured output is missing required schema fields: "
                + ", ".join(missing)
            )
