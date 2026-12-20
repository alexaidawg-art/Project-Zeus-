"""Agent identity and permission enforcement for Project Zeus."""

from dataclasses import dataclass

ZEUS_AGENT_ID = "zeus"
ZEUS_AGENT_NAME = "Zeus"
ZEUS_TASK_TYPES = frozenset({"development", "system"})

MERCHANT_AGENT_ID = "merchant"
MERCHANT_AGENT_NAME = "Merchant"
MERCHANT_TASK_TYPES = frozenset({"commerce"})


@dataclass(frozen=True)
class Agent:
    """An execution identity with explicitly bounded responsibilities."""

    agent_id: str
    name: str
    allowed_task_types: frozenset[str]

    def __post_init__(self) -> None:
        """Validate identity and permission definitions."""

        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

        if not isinstance(self.allowed_task_types, frozenset):
            raise TypeError(
                "allowed_task_types must be a frozenset"
            )

        if not self.allowed_task_types:
            raise ValueError(
                "allowed_task_types must not be empty"
            )

        for task_type in self.allowed_task_types:
            if not isinstance(task_type, str) or not task_type.strip():
                raise ValueError(
                    "permission task types must be non-empty strings"
                )

    def can_handle(self, task_type: str) -> bool:
        """Return whether this agent is authorized for a task type."""

        if not isinstance(task_type, str):
            raise TypeError("task_type must be a string")

        return task_type in self.allowed_task_types


def create_zeus_agent() -> Agent:
    """Return the built-in Zeus agent for development and system tasks."""
    return Agent(
        agent_id=ZEUS_AGENT_ID,
        name=ZEUS_AGENT_NAME,
        allowed_task_types=ZEUS_TASK_TYPES,
    )


def create_merchant_agent() -> Agent:
    """Return the built-in Merchant agent for commerce tasks."""
    return Agent(
        agent_id=MERCHANT_AGENT_ID,
        name=MERCHANT_AGENT_NAME,
        allowed_task_types=MERCHANT_TASK_TYPES,
    )
