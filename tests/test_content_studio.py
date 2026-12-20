"""Tests for Content Studio workflow operations and approval gates."""

import pytest

from zeus.agent import create_zeus_agent
from zeus.approval_manager import ApprovalManager
from zeus.content_models import ContentStatus
from zeus.content_studio import (
    CONTENT_APPROVAL_REQUESTED,
    CONTENT_ASSET_ATTACHED,
    CONTENT_ASSET_REGISTERED,
    CONTENT_DRAFT,
    CONTENT_DRAFTED,
    CONTENT_PUBLISH,
    CONTENT_PUBLISHED,
    CONTENT_REJECTED,
    CONTENT_REQUESTED,
    CONTENT_REVISED,
    CONTENT_REVISION_REQUESTED,
    CONTENT_SUBMITTED_FOR_REVIEW,
    ContentStudio,
    content_draft,
    content_publish,
    content_request,
    content_revise,
    create_content_agent,
    default_draft_generator,
    parse_generated_draft,
)
from zeus.event_log import EventLog
from zeus.llm_interface import LLMClient, LLMConfig, LLMResponseFormatError
from zeus.mock_provider import MockProvider
from zeus.task import Task, TaskStatus
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue


def make_studio(**overrides: object) -> ContentStudio:
    event_log = EventLog()
    values: dict[str, object] = {"event_log": event_log}
    values.update(overrides)
    return ContentStudio(**values)  # type: ignore[arg-type]


def request_and_generate(studio: ContentStudio) -> str:
    draft = studio.request_content(
        "Announce the launch",
        "social_post",
        "internal",
        tags=("launch",),
    )
    studio.generate_draft(draft.draft_id)
    return draft.draft_id


def test_create_content_agent_permissions() -> None:
    agent = create_content_agent()

    assert agent.agent_id == "content"
    assert agent.can_handle(CONTENT_DRAFT)
    assert agent.can_handle(CONTENT_PUBLISH)
    assert not agent.can_handle("commerce")


def test_task_builders_and_publish_requires_approval() -> None:
    request = content_request(
        "task-request",
        "draft-001",
        "content",
        brief="Announce the launch",
    )
    draft_task = content_draft("task-draft", "draft-001", "content")
    revise = content_revise(
        "task-revise",
        "draft-001",
        "content",
        title="Title",
        body="Body",
        author="alex",
    )
    publish = content_publish("task-publish", "draft-001", "content")

    assert request.task_type == "content_request"
    assert draft_task.input_data["requires_approval"] is False
    assert revise.input_data["title"] == "Title"
    assert publish.task_type == CONTENT_PUBLISH
    assert publish.input_data["requires_approval"] is True
    with pytest.raises(TypeError):
        content_revise(
            "task-revise",
            "draft-001",
            "content",
            title="Title",
            body="Body",
            author="alex",
            notes=1,  # type: ignore[arg-type]
        )


def test_default_generator_and_output_parsing() -> None:
    studio = make_studio()
    draft = studio.request_content("Brief text", "blog", "site")
    generated = default_draft_generator(draft)

    assert generated["title"] == "blog: Brief text"
    assert "Brief text" in generated["body"]
    assert parse_generated_draft("Plain body", "Fallback") == {
        "title": "Fallback",
        "body": "Plain body",
    }
    assert parse_generated_draft(
        '{"title": "T", "body": "B"}',
        "Fallback",
    ) == {"title": "T", "body": "B"}
    with pytest.raises(TypeError):
        default_draft_generator("nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_generated_draft(" ", "Fallback")
    with pytest.raises(ValueError, match="JSON must be an object"):
        parse_generated_draft('["not", "an", "object"]', "Fallback")
    with pytest.raises(LLMResponseFormatError):
        parse_generated_draft("{bad json", "Fallback")
    with pytest.raises(ValueError):
        parse_generated_draft('{"title": "T"}', "Fallback")


def test_studio_rejects_invalid_collaborators() -> None:
    with pytest.raises(TypeError):
        ContentStudio(approval_manager="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(task_queue="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(task_executor="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(agent="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(llm_client="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(draft_generator="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(store="nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ContentStudio(event_log="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="authorized"):
        ContentStudio(agent=create_zeus_agent())
    with pytest.raises(ValueError, match="explicit approval"):
        ContentStudio(
            approval_manager=ApprovalManager(
                auto_approve_task_types=frozenset({CONTENT_PUBLISH}),
            )
        )


def test_asset_organization_and_attachment() -> None:
    studio = make_studio()
    image = studio.register_asset(
        "Hero image",
        "image",
        "assets/hero.png",
        tags=("launch", "hero"),
        metadata={"width": 1200},
    )
    studio.register_asset(
        "Caption",
        "text",
        "assets/caption.txt",
        asset_id="asset-caption",
        tags=("launch",),
    )
    draft = studio.request_content(
        "Announce the launch",
        "social_post",
        "internal",
        tags=("launch",),
    )
    studio.attach_asset(draft.draft_id, image.asset_id)

    assert studio.list_assets(tag="hero") == (image,)
    assert studio.list_assets(asset_type="text")[0].asset_id == "asset-caption"
    assert studio.get_draft(draft.draft_id).asset_ids == (image.asset_id,)
    assert studio.event_log is not None
    assert studio.event_log.get_events_by_type(CONTENT_ASSET_REGISTERED)
    assert studio.event_log.get_events_by_type(CONTENT_ASSET_ATTACHED)

    with pytest.raises(ValueError, match="already attached"):
        studio.attach_asset(draft.draft_id, image.asset_id)
    with pytest.raises(KeyError):
        studio.attach_asset(draft.draft_id, "missing")
    with pytest.raises(ValueError, match="secret"):
        studio.register_asset(
            "Token file",
            "text",
            "assets/token.txt",
            metadata={"access_token": "nope"},
        )


def test_request_generate_review_and_event_log() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    draft = studio.get_draft(draft_id)

    assert draft.status is ContentStatus.IN_REVIEW
    assert len(draft.revisions) == 1
    assert draft.revisions[0].version == 1
    assert studio.list_drafts(status=ContentStatus.IN_REVIEW) == (draft,)
    assert studio.list_drafts(tag="launch") == (draft,)
    assert studio.list_published() == ()
    assert studio.event_log is not None
    assert studio.event_log.get_events_by_type(CONTENT_REQUESTED)
    assert studio.event_log.get_events_by_type(CONTENT_DRAFTED)
    assert studio.event_log.get_events_by_type(CONTENT_SUBMITTED_FOR_REVIEW)

    with pytest.raises(ValueError, match="requested drafts"):
        studio.generate_draft(draft_id)


def test_revision_flow_appends_immutable_version() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    first = studio.get_draft(draft_id).revisions[0]

    studio.request_revision(draft_id, "alex", "Shorten the body")
    revised = studio.submit_revision(
        draft_id,
        "Launch post",
        "Shorter body.",
        "alex",
        notes="v2",
    )

    assert revised.status is ContentStatus.IN_REVIEW
    assert len(revised.revisions) == 2
    assert revised.revisions[0] is first
    assert revised.revisions[1].version == 2
    assert studio.event_log is not None
    assert studio.event_log.get_events_by_type(CONTENT_REVISION_REQUESTED)
    assert studio.event_log.get_events_by_type(CONTENT_REVISED)

    studio.request_revision(draft_id, "alex", "again")
    with pytest.raises(ValueError, match="in review"):
        studio.request_revision(draft_id, "alex", "again")


def test_submit_revision_requires_revision_requested() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)

    with pytest.raises(ValueError, match="awaiting revision"):
        studio.submit_revision(draft_id, "T", "B", "alex")


def test_reject_blocks_publication_and_records_event() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    rejected = studio.reject_draft(draft_id, "alex", "Off brand")

    assert rejected.status is ContentStatus.REJECTED
    assert studio.list_published() == ()
    assert studio.event_log is not None
    assert studio.event_log.get_events_by_type(CONTENT_REJECTED)

    with pytest.raises(ValueError, match="in review"):
        studio.request_publish_approval(draft_id)
    with pytest.raises(ValueError, match="cannot be rejected"):
        studio.reject_draft(draft_id, "alex", "again")
    with pytest.raises(ValueError):
        studio.attach_asset(draft_id, "asset-001")


def test_publish_requires_explicit_approval_and_separate_store() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)

    assert approval_task.status is TaskStatus.AWAITING_APPROVAL
    assert studio.get_draft(draft_id).status is ContentStatus.IN_REVIEW
    assert studio.list_published() == ()
    assert studio.event_log is not None
    assert studio.event_log.get_events_by_type(CONTENT_APPROVAL_REQUESTED)

    with pytest.raises(ValueError, match="not explicitly approved"):
        studio.publish_draft(draft_id, approval_task)

    studio.approval_manager.approve(approval_task, "alex", "Ship it")
    published = studio.publish_draft(draft_id, approval_task)
    draft = studio.get_draft(draft_id)

    assert published.title == draft.revisions[0].title
    assert published.approved_by == "alex"
    assert draft.status is ContentStatus.PUBLISHED
    assert studio.list_published() == (published,)
    assert studio.list_drafts(status=ContentStatus.PUBLISHED) == (draft,)
    assert studio.event_log.get_events_by_type(CONTENT_PUBLISHED)
    assert studio.get_task(approval_task.task_id) is approval_task

    with pytest.raises(ValueError, match="not editable"):
        studio.attach_asset(draft_id, "asset-001")
    with pytest.raises(ValueError, match="in-review or approved"):
        studio.publish_draft(draft_id, approval_task)
    with pytest.raises(KeyError):
        studio.get_task("missing")


def test_published_draft_cannot_be_republished() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.approve(approval_task, "alex")
    studio.publish_draft(draft_id, approval_task)

    with pytest.raises(ValueError, match="in-review or approved"):
        studio.publish_draft(draft_id, approval_task)


def test_unapproved_in_review_draft_cannot_publish() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)

    with pytest.raises(ValueError, match="not explicitly approved"):
        studio.publish_draft(draft_id, approval_task)
    assert studio.list_published() == ()
    assert studio.get_draft(draft_id).status is ContentStatus.IN_REVIEW


def test_revision_requested_draft_cannot_request_or_publish() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    studio.request_revision(draft_id, "alex", "Need changes")

    with pytest.raises(ValueError, match="in review"):
        studio.request_publish_approval(draft_id)

    fake_task = content_publish("content_publish-draft-001", draft_id, "content")
    with pytest.raises(ValueError, match="in-review or approved"):
        studio.publish_draft(draft_id, fake_task)


def test_rejected_approval_cannot_publish() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.reject(approval_task, "alex", "Hold")

    with pytest.raises(ValueError, match="not explicitly approved"):
        studio.publish_draft(draft_id, approval_task)
    assert studio.list_published() == ()


def test_publish_rejects_mismatched_or_invalid_task() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.approve(approval_task, "alex")

    with pytest.raises(TypeError):
        studio.publish_draft(draft_id, "nope")  # type: ignore[arg-type]
    other = content_publish("other-publish", draft_id, "content")
    with pytest.raises(ValueError, match="does not match"):
        studio.publish_draft(draft_id, other)
    draft_task = content_draft("content_draft-other", draft_id, "content")
    with pytest.raises(ValueError, match="content_publish"):
        studio.publish_draft(draft_id, draft_task)


def test_callable_and_llm_generation() -> None:
    def generator(draft: object) -> dict[str, str]:
        return {"title": "Callable title", "body": "Callable body"}

    callable_studio = make_studio(draft_generator=generator)
    draft_id = request_and_generate(callable_studio)
    assert callable_studio.get_draft(draft_id).revisions[0].title == (
        "Callable title"
    )

    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-model"),
        provider=MockProvider(
            "mock",
            responses='{"title": "Mock title", "body": "Mock body"}',
        ),
    )
    llm_studio = make_studio(llm_client=client)
    llm_draft_id = request_and_generate(llm_studio)
    revision = llm_studio.get_draft(llm_draft_id).revisions[0]
    assert revision.title == "Mock title"
    assert revision.body == "Mock body"


def test_invalid_generator_output_fails_draft_task() -> None:
    studio = make_studio(draft_generator=lambda draft: {"title": "", "body": "x"})
    draft = studio.request_content("Brief", "blog", "site")

    with pytest.raises(ValueError, match="title"):
        studio.generate_draft(draft.draft_id)
    assert studio.get_draft(draft.draft_id).status is ContentStatus.DRAFTING
    assert studio.list_published() == ()

    bad_type = make_studio(draft_generator=lambda draft: "nope")
    bad_draft = bad_type.request_content("Brief", "blog", "site")
    with pytest.raises(ValueError, match="dictionary"):
        bad_type.generate_draft(bad_draft.draft_id)


def test_plain_text_llm_output_uses_fallback_title() -> None:
    client = LLMClient(
        LLMConfig(provider_name="mock", model_name="mock-model"),
        provider=MockProvider("mock", responses="Plain generated body"),
    )
    studio = make_studio(llm_client=client)
    draft_id = request_and_generate(studio)
    revision = studio.get_draft(draft_id).revisions[0]

    assert revision.body == "Plain generated body"
    assert revision.title.startswith("social_post:")


def test_archive_and_duplicate_publish_approval() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    studio.request_publish_approval(draft_id)

    with pytest.raises(ValueError, match="approval already requested"):
        studio.request_publish_approval(draft_id)

    archived = studio.archive_draft(draft_id)
    assert archived.status is ContentStatus.ARCHIVED
    with pytest.raises(ValueError, match="Invalid content transition"):
        studio.archive_draft(draft_id)


def test_request_publish_requires_revision() -> None:
    studio = make_studio()
    draft = studio.request_content("Brief", "blog", "site")

    with pytest.raises(ValueError, match="in review"):
        studio.request_publish_approval(draft.draft_id)


def test_unauthorized_agent_cannot_request_content() -> None:
    studio = make_studio()
    with pytest.raises(ValueError, match="authorized"):
        studio.request_content(
            "Brief",
            "blog",
            "site",
            agent=create_zeus_agent(),
        )
    with pytest.raises(TypeError):
        studio.generate_draft("draft-001", agent="nope")  # type: ignore[arg-type]


def test_publish_rejects_task_without_requires_approval_flag() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.approve(approval_task, "alex")
    approval_task.input_data["requires_approval"] = False

    with pytest.raises(ValueError, match="must require approval"):
        studio.publish_draft(draft_id, approval_task)
    assert studio.list_published() == ()


def test_studio_accepts_shared_m02_collaborators() -> None:
    event_log = EventLog()
    manager = ApprovalManager(
        auto_approve_task_types=frozenset(
            {"content_request", "content_draft", "content_revise"}
        ),
        event_log=event_log,
    )
    queue = TaskQueue(event_log=event_log)
    executor = TaskExecutor(approval_manager=manager, event_log=event_log)
    studio = ContentStudio(
        approval_manager=manager,
        task_queue=queue,
        task_executor=executor,
        event_log=event_log,
        agent=create_content_agent(),
    )
    draft_id = request_and_generate(studio)
    assert studio.get_draft(draft_id).status is ContentStatus.IN_REVIEW
    assert studio.list_published() == ()


def test_studio_without_event_log_still_operates() -> None:
    studio = ContentStudio()
    draft = studio.request_content("Brief", "blog", "site")
    studio.generate_draft(draft.draft_id)
    assert studio.event_log is None
    assert studio.list_published() == ()


def test_second_studio_reuses_registered_handlers() -> None:
    event_log = EventLog()
    manager = ApprovalManager(
        auto_approve_task_types=frozenset(
            {"content_request", "content_draft", "content_revise"}
        ),
        event_log=event_log,
    )
    executor = TaskExecutor(approval_manager=manager, event_log=event_log)
    first = ContentStudio(
        approval_manager=manager,
        task_executor=executor,
        event_log=event_log,
    )
    second = ContentStudio(
        approval_manager=manager,
        task_queue=TaskQueue(event_log=event_log),
        task_executor=executor,
        event_log=event_log,
    )
    draft_id = request_and_generate(first)
    assert first.get_draft(draft_id).status is ContentStatus.IN_REVIEW
    assert second.task_executor.has_handler(CONTENT_DRAFT)


def test_defensive_handler_and_publish_guards() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    draft = studio.get_draft(draft_id)

    with pytest.raises(ValueError, match="drafting"):
        studio._handle_draft(
            content_draft("handler-draft", draft_id, "content")
        )

    studio.request_revision(draft_id, "alex", "Need changes")
    studio.submit_revision(draft_id, "Title", "Body", "alex")
    with pytest.raises(ValueError, match="awaiting revision"):
        studio._handle_revise(
            content_revise(
                "handler-revise",
                draft_id,
                "content",
                title="Title",
                body="Body",
                author="alex",
            )
        )

    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.approve(approval_task, "alex")
    with pytest.raises(ValueError, match="approved before publication"):
        studio._handle_publish(approval_task)

    draft.transition(ContentStatus.APPROVED)
    approval_task.input_data["requires_approval"] = False
    with pytest.raises(ValueError, match="must require approval"):
        studio._handle_publish(approval_task)
    approval_task.input_data["requires_approval"] = True

    orphan = content_publish("orphan-publish", draft_id, "content")
    with pytest.raises(ValueError, match="no approval record"):
        studio._handle_publish(orphan)


def test_in_review_draft_without_revisions_cannot_request_publish() -> None:
    studio = make_studio()
    draft = studio.request_content("Brief", "blog", "site")
    studio.generate_draft(draft.draft_id)
    studio.get_draft(draft.draft_id)._revisions.clear()

    with pytest.raises(ValueError, match="must have a revision"):
        studio.request_publish_approval(draft.draft_id)


def test_publish_approval_detects_policy_bypass() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    studio.approval_manager._auto_approve_task_types = frozenset(
        {
            "content_request",
            "content_draft",
            "content_revise",
            "content_publish",
        }
    )

    with pytest.raises(ValueError, match="explicit human approval"):
        studio.request_publish_approval(draft_id)


def test_failed_revision_and_publish_tasks_raise() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    studio.request_revision(draft_id, "alex", "Need changes")

    def boom(task: Task) -> dict[str, str]:
        raise ValueError("revision boom")

    studio.task_executor._handlers["content_revise"] = boom

    with pytest.raises(ValueError, match="revision boom"):
        studio.submit_revision(draft_id, "Title", "Body", "alex")

    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.approve(approval_task, "alex")
    studio.get_draft(draft_id)._revisions.clear()

    with pytest.raises(ValueError, match="no revisions"):
        studio.publish_draft(draft_id, approval_task)


def test_publish_detects_missing_snapshot() -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)
    approval_task = studio.request_publish_approval(draft_id)
    studio.approval_manager.approve(approval_task, "alex")
    studio.store.get_published_for_draft = (  # type: ignore[method-assign]
        lambda draft_id: None
    )

    with pytest.raises(ValueError, match="did not create a published snapshot"):
        studio.publish_draft(draft_id, approval_task)


def test_publish_builder_requires_approval_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = make_studio()
    draft_id = request_and_generate(studio)

    def fake_publish(*args: object, **kwargs: object) -> Task:
        task = content_publish(*args, **kwargs)  # type: ignore[arg-type]
        task.input_data["requires_approval"] = False
        return task

    monkeypatch.setattr(
        "zeus.content_studio.content_publish",
        fake_publish,
    )
    with pytest.raises(ValueError, match="must require approval"):
        studio.request_publish_approval(draft_id)


def test_queue_claim_mismatch_is_rejected() -> None:
    studio = make_studio()
    blocker = Task(
        task_id="blocker",
        task_type="content_request",
        description="Block the queue",
        assigned_agent="content",
        priority=99,
        input_data={"draft_id": "draft-blocker", "brief": "x"},
    )
    studio.approval_manager.request_approval(blocker)
    studio.task_queue.enqueue(blocker, studio.agent)

    with pytest.raises(ValueError, match="could not be claimed"):
        studio.request_content("Brief", "blog", "site")


def test_unapproved_submitted_task_cannot_run() -> None:
    studio = make_studio()
    pending = content_publish("pending-publish", "draft-001", "content")
    studio.approval_manager.request_approval(pending)

    with pytest.raises(ValueError, match="only approved content tasks"):
        studio._run_approved_task(
            pending,
            studio.agent,
            already_submitted=True,
        )
