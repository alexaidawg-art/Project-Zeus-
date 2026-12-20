
"""Tests for Project Zeus agent identity and permissions."""

import pytest

from zeus.agent import (
    MERCHANT_TASK_TYPES,
    ZEUS_TASK_TYPES,
    Agent,
    create_merchant_agent,
    create_zeus_agent,
)


@pytest.fixture
def zeus_agent() -> Agent:
    return Agent(
        agent_id="zeus",
        name="Zeus",
        allowed_task_types=frozenset({"development", "system"}),
    )


@pytest.fixture
def merchant_agent() -> Agent:
    return Agent(
        agent_id="merchant",
        name="Merchant",
        allowed_task_types=frozenset({"commerce"}),
    )


def test_agent_creation(zeus_agent: Agent) -> None:
    assert zeus_agent.agent_id == "zeus"
    assert zeus_agent.name == "Zeus"


def test_agent_accepts_authorized_task_type(
    zeus_agent: Agent,
) -> None:
    assert zeus_agent.can_handle("development")
    assert zeus_agent.can_handle("system")


def test_agent_rejects_unauthorized_task_type(
    zeus_agent: Agent,
) -> None:
    assert not zeus_agent.can_handle("commerce")


def test_merchant_accepts_commerce(
    merchant_agent: Agent,
) -> None:
    assert merchant_agent.can_handle("commerce")


def test_merchant_rejects_development(
    merchant_agent: Agent,
) -> None:
    assert not merchant_agent.can_handle("development")


def test_agent_rejects_unknown_task_type(
    zeus_agent: Agent,
) -> None:
    assert not zeus_agent.can_handle("unknown")


@pytest.mark.parametrize(
    "field,value",
    [
        ("agent_id", ""),
        ("name", ""),
    ],
)
def test_agent_rejects_empty_required_fields(
    field: str,
    value: str,
) -> None:
    values = {
        "agent_id": "test-agent",
        "name": "Test Agent",
        "allowed_task_types": frozenset({"development"}),
    }
    values[field] = value

    with pytest.raises(ValueError):
        Agent(**values)


def test_agent_rejects_empty_permissions() -> None:
    with pytest.raises(ValueError):
        Agent(
            agent_id="test",
            name="Test",
            allowed_task_types=frozenset(),
        )


def test_agent_rejects_invalid_permission_type() -> None:
    with pytest.raises(TypeError):
        Agent(
            agent_id="test",
            name="Test",
            allowed_task_types={"development"},
        )


def test_agent_rejects_non_string_task_type() -> None:
    agent = Agent(
        agent_id="test",
        name="Test",
        allowed_task_types=frozenset({"development"}),
    )

    with pytest.raises(TypeError):
        agent.can_handle(123)


def test_agent_permissions_are_immutable(
    zeus_agent: Agent,
) -> None:
    with pytest.raises(AttributeError):
        zeus_agent.allowed_task_types = frozenset({"commerce"})


def test_agent_rejects_whitespace_permission() -> None:
    with pytest.raises(ValueError):
        Agent(
            agent_id="test",
            name="Test",
            allowed_task_types=frozenset({"development", " "}),
        )


def test_agent_rejects_non_string_permission() -> None:
    with pytest.raises(ValueError):
        Agent(
            agent_id="test",
            name="Test",
            allowed_task_types=frozenset({"development", ""}),
        )


def test_agent_does_not_accept_partial_task_type(
    zeus_agent: Agent,
) -> None:
    assert not zeus_agent.can_handle("develop")
    assert not zeus_agent.can_handle("development-extra")


def test_create_zeus_agent_uses_bounded_permissions() -> None:
    agent = create_zeus_agent()

    assert agent.agent_id == "zeus"
    assert agent.name == "Zeus"
    assert agent.allowed_task_types == ZEUS_TASK_TYPES
    assert agent.allowed_task_types == frozenset({"development", "system"})
    assert agent.can_handle("development")
    assert agent.can_handle("system")
    assert not agent.can_handle("commerce")


def test_create_merchant_agent_uses_bounded_permissions() -> None:
    agent = create_merchant_agent()

    assert agent.agent_id == "merchant"
    assert agent.name == "Merchant"
    assert agent.allowed_task_types == MERCHANT_TASK_TYPES
    assert agent.allowed_task_types == frozenset({"commerce"})
    assert agent.can_handle("commerce")
    assert not agent.can_handle("development")
    assert not agent.can_handle("system")
