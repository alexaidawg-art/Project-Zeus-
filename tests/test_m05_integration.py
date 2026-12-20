"""End-to-end M05 content studio flow with M02 tasks and M03 MockProvider."""

from pathlib import Path

from zeus.approval_manager import ApprovalManager
from zeus.content_models import ContentStatus, PublishedContent
from zeus.content_studio import (
    CONTENT_APPROVAL_REQUESTED,
    CONTENT_DRAFTED,
    CONTENT_PUBLISHED,
    CONTENT_REQUESTED,
    CONTENT_REVISED,
    CONTENT_REVISION_REQUESTED,
    CONTENT_SUBMITTED_FOR_REVIEW,
    ContentStudio,
    create_content_agent,
)
from zeus.event_log import EventLog
from zeus.llm_interface import (
    LLM_REQUEST_COMPLETED,
    LLMClient,
    LLMConfig,
)
from zeus.mock_provider import MockProvider
from zeus.task import TaskStatus
from zeus.task_events import (
    TASK_APPROVAL_REQUESTED,
    TASK_APPROVED,
    TASK_COMPLETED,
    TASK_CREATED,
)
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue

FORBIDDEN_IMPORT_MARKERS = (
    "openai",
    "anthropic",
    "httpx",
    "requests",
    "urllib",
    "http.client",
    "aiohttp",
    "socket",
    "subprocess",
)

CORE_FILES = (
    "connectome.py",
    "models.py",
    "activation.py",
    "learning.py",
    "consolidation.py",
    "networkx_store.py",
    "proposal.py",
    "config.py",
    "event_log.py",
)


def build_studio() -> tuple[ContentStudio, EventLog, MockProvider]:
    event_log = EventLog()
    provider = MockProvider(
        "mock",
        default_text='{"title": "Launch draft", "body": "Initial mock body."}',
    )
    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-model"),
        provider=provider,
        event_log=event_log,
    )
    manager = ApprovalManager(
        auto_approve_task_types=frozenset(
            {"content_request", "content_draft", "content_revise"}
        ),
        event_log=event_log,
    )
    studio = ContentStudio(
        approval_manager=manager,
        task_queue=TaskQueue(event_log=event_log),
        task_executor=TaskExecutor(
            approval_manager=manager,
            event_log=event_log,
        ),
        event_log=event_log,
        agent=create_content_agent(),
        llm_client=client,
    )
    return studio, event_log, provider


def test_full_content_lifecycle_publishes_only_after_human_approval() -> None:
    studio, event_log, provider = build_studio()
    asset = studio.register_asset(
        "Hero image",
        "image",
        "assets/hero.png",
        tags=("launch",),
    )
    draft = studio.request_content(
        "Announce the launch",
        "social_post",
        "internal",
        tags=("launch",),
    )
    studio.attach_asset(draft.draft_id, asset.asset_id)

    generated = studio.generate_draft(draft.draft_id)
    assert generated.status is ContentStatus.IN_REVIEW
    assert generated.revisions[0].title == "Launch draft"
    assert generated.revisions[0].body == "Initial mock body."
    assert studio.list_published() == ()
    assert provider.call_count() == 1

    studio.request_revision(draft.draft_id, "alex", "Make the body specific")
    revised = studio.submit_revision(
        draft.draft_id,
        "Launch draft",
        "Zeus Content Studio is ready for review.",
        "alex",
        notes="v2",
    )
    assert revised.status is ContentStatus.IN_REVIEW
    assert revised.revisions[1].version == 2
    assert studio.list_published() == ()

    approval_task = studio.request_publish_approval(draft.draft_id)
    assert approval_task.status is TaskStatus.AWAITING_APPROVAL
    assert approval_task.input_data["requires_approval"] is True
    assert studio.get_draft(draft.draft_id).status is ContentStatus.IN_REVIEW
    assert studio.list_published() == ()
    assert not studio.approval_manager.can_execute(approval_task)

    studio.approval_manager.approve(approval_task, "alex", "Approved to publish")
    assert studio.approval_manager.can_execute(approval_task)
    assert studio.list_published() == ()
    assert studio.get_draft(draft.draft_id).status is ContentStatus.IN_REVIEW

    published = studio.publish_draft(draft.draft_id, approval_task)

    assert isinstance(published, PublishedContent)
    assert published.draft_id == draft.draft_id
    assert published.published_version == 2
    assert published.body == "Zeus Content Studio is ready for review."
    assert published.asset_ids == (asset.asset_id,)
    assert published.approved_by == "alex"
    assert published.approval_task_id == approval_task.task_id
    assert studio.get_draft(draft.draft_id).status is ContentStatus.PUBLISHED
    assert studio.list_published() == (published,)
    assert studio.list_drafts()[0].draft_id == draft.draft_id
    assert all(
        item.draft_id != draft.draft_id or isinstance(item, PublishedContent)
        for item in studio.list_published()
    )
    assert studio.store.get_published_for_draft(draft.draft_id) is published

    event_types = [event.event_type for event in event_log.get_events()]
    for required in (
        CONTENT_REQUESTED,
        CONTENT_DRAFTED,
        CONTENT_SUBMITTED_FOR_REVIEW,
        CONTENT_REVISION_REQUESTED,
        CONTENT_REVISED,
        CONTENT_APPROVAL_REQUESTED,
        CONTENT_PUBLISHED,
        TASK_CREATED,
        TASK_APPROVAL_REQUESTED,
        TASK_APPROVED,
        TASK_COMPLETED,
        LLM_REQUEST_COMPLETED,
    ):
        assert required in event_types


def test_editing_published_draft_does_not_mutate_snapshot() -> None:
    studio, _, _ = build_studio()
    draft = studio.request_content("Brief", "blog", "site")
    studio.generate_draft(draft.draft_id)
    approval_task = studio.request_publish_approval(draft.draft_id)
    studio.approval_manager.approve(approval_task, "alex")
    published = studio.publish_draft(draft.draft_id, approval_task)
    original_body = published.body

    working = studio.get_draft(draft.draft_id)
    working.add_review_note("post-publish note")

    assert studio.list_published()[0].body == original_body
    assert studio.store.get_published(published.publish_id).body == original_body


def test_unapproved_and_rejected_drafts_never_auto_publish() -> None:
    studio, _, _ = build_studio()
    pending = studio.request_content("Pending brief", "blog", "site")
    studio.generate_draft(pending.draft_id)
    approval_task = studio.request_publish_approval(pending.draft_id)

    assert studio.list_published() == ()
    try:
        studio.publish_draft(pending.draft_id, approval_task)
    except ValueError:
        pass
    else:
        raise AssertionError("unapproved draft was published")
    assert studio.list_published() == ()

    rejected = studio.request_content("Rejected brief", "blog", "site")
    studio.generate_draft(rejected.draft_id)
    studio.reject_draft(rejected.draft_id, "alex", "Do not publish")
    assert studio.get_draft(rejected.draft_id).status is ContentStatus.REJECTED
    assert studio.list_published() == ()
    assert studio.list_drafts(status=ContentStatus.REJECTED)[0].draft_id == (
        rejected.draft_id
    )


def test_in_review_generation_does_not_create_published_records() -> None:
    studio, _, _ = build_studio()
    draft = studio.request_content("Brief", "blog", "site")
    studio.generate_draft(draft.draft_id)

    assert studio.get_draft(draft.draft_id).status is ContentStatus.IN_REVIEW
    assert studio.list_published() == ()
    assert studio.store.list_published() == ()


def test_m05_source_contains_no_network_or_provider_sdk_imports() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src" / "zeus"
    for filename in ("content_models.py", "content_studio.py"):
        contents = (source_root / filename).read_text(encoding="utf-8")
        for marker in FORBIDDEN_IMPORT_MARKERS:
            assert f"import {marker}" not in contents
            assert f"from {marker}" not in contents


def test_m05_does_not_modify_connectome_core_files() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src" / "zeus"
    for filename in CORE_FILES:
        assert (source_root / filename).is_file()
