"""Controlled content studio workflow built on M02 tasks and approvals."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from zeus.agent import Agent
from zeus.approval_manager import ApprovalDecision, ApprovalManager
from zeus.content_models import (
    ContentAsset,
    ContentDraft,
    ContentRevision,
    ContentStatus,
    ContentStore,
    PublishedContent,
    _validate_text,
)
from zeus.event_log import EventLog
from zeus.llm_interface import LLMClient, parse_json_value
from zeus.task import Task, TaskStatus
from zeus.task_events import require_event_log, submit_task
from zeus.task_executor import TaskExecutor
from zeus.task_queue import TaskQueue

CONTENT_AGENT_ID = "content"
CONTENT_AGENT_NAME = "Content"
CONTENT_REQUEST = "content_request"
CONTENT_DRAFT = "content_draft"
CONTENT_REVISE = "content_revise"
CONTENT_PUBLISH = "content_publish"
CONTENT_TASK_TYPES = frozenset(
    {CONTENT_REQUEST, CONTENT_DRAFT, CONTENT_REVISE, CONTENT_PUBLISH}
)
AUTO_APPROVE_CONTENT_TASK_TYPES = frozenset(
    {CONTENT_REQUEST, CONTENT_DRAFT, CONTENT_REVISE}
)

CONTENT_REQUESTED = "content_requested"
CONTENT_DRAFTED = "content_drafted"
CONTENT_SUBMITTED_FOR_REVIEW = "content_submitted_for_review"
CONTENT_REVISION_REQUESTED = "content_revision_requested"
CONTENT_REVISED = "content_revised"
CONTENT_REJECTED = "content_rejected"
CONTENT_APPROVAL_REQUESTED = "content_approval_requested"
CONTENT_PUBLISHED = "content_published"
CONTENT_ASSET_REGISTERED = "content_asset_registered"
CONTENT_ASSET_ATTACHED = "content_asset_attached"
CONTENT_ARCHIVED = "content_archived"

CONTENT_EVENT_TYPES: tuple[str, ...] = (
    CONTENT_REQUESTED,
    CONTENT_DRAFTED,
    CONTENT_SUBMITTED_FOR_REVIEW,
    CONTENT_REVISION_REQUESTED,
    CONTENT_REVISED,
    CONTENT_REJECTED,
    CONTENT_APPROVAL_REQUESTED,
    CONTENT_PUBLISHED,
    CONTENT_ASSET_REGISTERED,
    CONTENT_ASSET_ATTACHED,
    CONTENT_ARCHIVED,
)

DraftGenerator = Callable[[ContentDraft], dict[str, str]]
RevisionGenerator = Callable[[ContentDraft, str, str], dict[str, str]]


def create_content_agent() -> Agent:
    """Return the built-in content agent with bounded content permissions."""
    return Agent(
        agent_id=CONTENT_AGENT_ID,
        name=CONTENT_AGENT_NAME,
        allowed_task_types=CONTENT_TASK_TYPES,
    )


def default_draft_generator(draft: ContentDraft) -> dict[str, str]:
    """Return deterministic template title and body for a requested draft."""
    if not isinstance(draft, ContentDraft):
        raise TypeError("draft must be a ContentDraft")
    return {
        "title": f"{draft.content_type}: {draft.brief}",
        "body": (
            f"Channel: {draft.channel}\n"
            f"Type: {draft.content_type}\n\n"
            f"{draft.brief}"
        ),
    }


def content_request(
    task_id: str,
    draft_id: str,
    assigned_agent: str,
    *,
    brief: str,
    priority: int = 1,
) -> Task:
    """Build an M02 task that records a content request."""
    return Task(
        task_id=_validate_text(task_id, "task_id"),
        task_type=CONTENT_REQUEST,
        description=f"Request content {draft_id}",
        assigned_agent=_validate_text(assigned_agent, "assigned_agent"),
        priority=priority,
        input_data={
            "draft_id": _validate_text(draft_id, "draft_id"),
            "brief": _validate_text(brief, "brief"),
            "requires_approval": False,
        },
    )


def content_draft(
    task_id: str,
    draft_id: str,
    assigned_agent: str,
    *,
    priority: int = 1,
) -> Task:
    """Build an M02 task that generates the first draft revision."""
    return Task(
        task_id=_validate_text(task_id, "task_id"),
        task_type=CONTENT_DRAFT,
        description=f"Generate draft {draft_id}",
        assigned_agent=_validate_text(assigned_agent, "assigned_agent"),
        priority=priority,
        input_data={
            "draft_id": _validate_text(draft_id, "draft_id"),
            "requires_approval": False,
        },
    )


def content_revise(
    task_id: str,
    draft_id: str,
    assigned_agent: str,
    *,
    title: str,
    body: str,
    author: str,
    notes: str = "",
    priority: int = 1,
) -> Task:
    """Build an M02 task that appends a reviewed revision."""
    if not isinstance(notes, str):
        raise TypeError("notes must be a string")
    return Task(
        task_id=_validate_text(task_id, "task_id"),
        task_type=CONTENT_REVISE,
        description=f"Revise draft {draft_id}",
        assigned_agent=_validate_text(assigned_agent, "assigned_agent"),
        priority=priority,
        input_data={
            "draft_id": _validate_text(draft_id, "draft_id"),
            "title": _validate_text(title, "title"),
            "body": _validate_text(body, "body"),
            "author": _validate_text(author, "author"),
            "notes": notes,
            "requires_approval": False,
        },
    )


def content_publish(
    task_id: str,
    draft_id: str,
    assigned_agent: str,
    *,
    priority: int = 1,
) -> Task:
    """Build an M02 publish task that always requires explicit approval."""
    return Task(
        task_id=_validate_text(task_id, "task_id"),
        task_type=CONTENT_PUBLISH,
        description=f"Publish draft {draft_id}",
        assigned_agent=_validate_text(assigned_agent, "assigned_agent"),
        priority=priority,
        input_data={
            "draft_id": _validate_text(draft_id, "draft_id"),
            "requires_approval": True,
        },
    )


def parse_generated_draft(text: str, fallback_title: str) -> dict[str, str]:
    """Parse untrusted generator or model output into title and body."""
    fallback = _validate_text(fallback_title, "fallback_title")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("generated draft text must be a non-empty string")
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        payload = parse_json_value(stripped)
        if not isinstance(payload, dict):
            raise ValueError("generated draft JSON must be an object")
        title = payload.get("title", fallback)
        body = payload.get("body")
        return {
            "title": _validate_text(title, "title"),
            "body": _validate_text(body, "body"),
        }
    return {"title": fallback, "body": stripped}


class ContentStudio:
    """Organize assets and drafts, then publish only after explicit approval."""

    def __init__(
        self,
        approval_manager: ApprovalManager | None = None,
        task_queue: TaskQueue | None = None,
        task_executor: TaskExecutor | None = None,
        event_log: EventLog | None = None,
        agent: Agent | None = None,
        llm_client: LLMClient | None = None,
        draft_generator: DraftGenerator | None = None,
        store: ContentStore | None = None,
    ) -> None:
        self.event_log = require_event_log(event_log)
        if approval_manager is None:
            approval_manager = ApprovalManager(
                auto_approve_task_types=AUTO_APPROVE_CONTENT_TASK_TYPES,
                event_log=self.event_log,
            )
        elif not isinstance(approval_manager, ApprovalManager):
            raise TypeError(
                "approval_manager must be an ApprovalManager or None"
            )
        probe = content_publish(
            "probe-publish",
            "probe-draft",
            CONTENT_AGENT_ID,
        )
        if not approval_manager.requires_approval(probe):
            raise ValueError(
                "content_publish tasks must require explicit approval"
            )

        if task_queue is None:
            task_queue = TaskQueue(event_log=self.event_log)
        elif not isinstance(task_queue, TaskQueue):
            raise TypeError("task_queue must be a TaskQueue or None")

        if task_executor is None:
            task_executor = TaskExecutor(
                approval_manager=approval_manager,
                event_log=self.event_log,
            )
        elif not isinstance(task_executor, TaskExecutor):
            raise TypeError("task_executor must be a TaskExecutor or None")

        if agent is None:
            agent = create_content_agent()
        elif not isinstance(agent, Agent):
            raise TypeError("agent must be an Agent or None")
        for task_type in CONTENT_TASK_TYPES:
            if not agent.can_handle(task_type):
                raise ValueError(
                    "agent is not authorized for content task types"
                )

        if llm_client is not None and not isinstance(llm_client, LLMClient):
            raise TypeError("llm_client must be an LLMClient or None")
        if draft_generator is not None and not callable(draft_generator):
            raise TypeError("draft_generator must be callable or None")
        if store is None:
            store = ContentStore()
        elif not isinstance(store, ContentStore):
            raise TypeError("store must be a ContentStore or None")

        self.approval_manager = approval_manager
        self.task_queue = task_queue
        self.task_executor = task_executor
        self.agent = agent
        self.llm_client = llm_client
        self.draft_generator = draft_generator
        self.store = store
        self._tasks: dict[str, Task] = {}
        self._id_counters = {
            "draft": 0,
            "asset": 0,
            "publish": 0,
        }
        self._register_handlers()

    def register_asset(
        self,
        name: str,
        asset_type: str,
        uri_or_path: str,
        *,
        asset_id: str | None = None,
        tags: tuple[str, ...] | list[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ContentAsset:
        """Register immutable asset metadata."""
        asset = ContentAsset(
            asset_id=asset_id or self._next_id("asset", "asset"),
            name=name,
            asset_type=asset_type,
            uri_or_path=uri_or_path,
            tags=tuple(tags),
            metadata={} if metadata is None else metadata,
        )
        stored = self.store.add_asset(asset)
        self._record(
            CONTENT_ASSET_REGISTERED,
            {
                "asset_id": stored.asset_id,
                "name": stored.name,
                "asset_type": stored.asset_type,
                "tags": list(stored.tags),
            },
        )
        return stored

    def list_assets(
        self,
        tag: str | None = None,
        asset_type: str | None = None,
    ) -> tuple[ContentAsset, ...]:
        """Return registered assets."""
        return self.store.list_assets(tag=tag, asset_type=asset_type)

    def attach_asset(self, draft_id: str, asset_id: str) -> ContentDraft:
        """Attach a registered asset to an editable draft."""
        draft = self.store.get_draft(draft_id)
        self._require_editable(draft)
        self.store.get_asset(asset_id)
        draft.attach_asset(asset_id)
        self._record(
            CONTENT_ASSET_ATTACHED,
            {
                "draft_id": draft.draft_id,
                "asset_id": asset_id,
                "status": draft.status.value,
            },
        )
        return draft

    def request_content(
        self,
        brief: str,
        content_type: str,
        channel: str,
        *,
        draft_id: str | None = None,
        tags: tuple[str, ...] | list[str] = (),
        agent: Agent | None = None,
    ) -> ContentDraft:
        """Create a requested draft and record the content request task."""
        executing_agent = self._resolve_agent(agent)
        draft = ContentDraft(
            draft_id=draft_id or self._next_id("draft", "draft"),
            content_type=content_type,
            channel=channel,
            brief=brief,
            tags=tuple(tags),
        )
        self.store.add_draft(draft)
        task = content_request(
            f"{CONTENT_REQUEST}-{draft.draft_id}",
            draft.draft_id,
            executing_agent.agent_id,
            brief=draft.brief,
        )
        self._run_approved_task(task, executing_agent)
        self._record(
            CONTENT_REQUESTED,
            {
                "draft_id": draft.draft_id,
                "content_type": draft.content_type,
                "channel": draft.channel,
                "status": draft.status.value,
                "task_id": task.task_id,
                "agent_id": executing_agent.agent_id,
            },
        )
        return draft

    def generate_draft(
        self,
        draft_id: str,
        *,
        agent: Agent | None = None,
    ) -> ContentDraft:
        """Generate revision v1 through M02 execution and submit it for review."""
        executing_agent = self._resolve_agent(agent)
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.REQUESTED:
            raise ValueError("only requested drafts may be generated")
        draft.transition(ContentStatus.DRAFTING)
        task = content_draft(
            f"{CONTENT_DRAFT}-{draft.draft_id}",
            draft.draft_id,
            executing_agent.agent_id,
        )
        executed = self._run_approved_task(task, executing_agent)
        if executed.status is not TaskStatus.COMPLETED:
            raise ValueError(
                executed.error or "draft generation failed"
            )
        return self.store.get_draft(draft_id)

    def request_revision(
        self,
        draft_id: str,
        reviewer: str,
        feedback: str,
    ) -> ContentDraft:
        """Request changes to a draft that is in review."""
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.IN_REVIEW:
            raise ValueError("only drafts in review may request revision")
        reviewer_name = _validate_text(reviewer, "reviewer")
        note = _validate_text(feedback, "feedback")
        draft.transition(ContentStatus.REVISION_REQUESTED)
        draft.add_review_note(f"{reviewer_name}: {note}")
        self._record(
            CONTENT_REVISION_REQUESTED,
            {
                "draft_id": draft.draft_id,
                "reviewer": reviewer_name,
                "feedback": note,
                "status": draft.status.value,
            },
        )
        return draft

    def submit_revision(
        self,
        draft_id: str,
        title: str,
        body: str,
        author: str,
        notes: str = "",
        *,
        agent: Agent | None = None,
    ) -> ContentDraft:
        """Append an immutable revision and return the draft to review."""
        executing_agent = self._resolve_agent(agent)
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.REVISION_REQUESTED:
            raise ValueError(
                "only drafts awaiting revision may submit a revision"
            )
        next_version = len(draft.revisions) + 1
        task = content_revise(
            f"{CONTENT_REVISE}-{draft.draft_id}-v{next_version}",
            draft.draft_id,
            executing_agent.agent_id,
            title=title,
            body=body,
            author=author,
            notes=notes,
        )
        executed = self._run_approved_task(task, executing_agent)
        if executed.status is not TaskStatus.COMPLETED:
            raise ValueError(executed.error or "revision submission failed")
        return self.store.get_draft(draft_id)

    def reject_draft(
        self,
        draft_id: str,
        reviewer: str,
        reason: str,
    ) -> ContentDraft:
        """Reject a draft so it cannot be published."""
        draft = self.store.get_draft(draft_id)
        if draft.status in {
            ContentStatus.PUBLISHED,
            ContentStatus.REJECTED,
            ContentStatus.ARCHIVED,
        }:
            raise ValueError("draft cannot be rejected from its current status")
        reviewer_name = _validate_text(reviewer, "reviewer")
        rejection_reason = _validate_text(reason, "reason")
        draft.transition(ContentStatus.REJECTED)
        draft.add_review_note(f"{reviewer_name}: {rejection_reason}")
        self._record(
            CONTENT_REJECTED,
            {
                "draft_id": draft.draft_id,
                "reviewer": reviewer_name,
                "reason": rejection_reason,
                "status": draft.status.value,
            },
        )
        return draft

    def request_publish_approval(
        self,
        draft_id: str,
        agent: Agent | None = None,
    ) -> Task:
        """Create a publish task and submit it for explicit human approval."""
        executing_agent = self._resolve_agent(agent)
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.IN_REVIEW:
            raise ValueError(
                "only drafts in review may request publish approval"
            )
        if not draft.revisions:
            raise ValueError("draft must have a revision before publication")
        task = content_publish(
            f"{CONTENT_PUBLISH}-{draft.draft_id}",
            draft.draft_id,
            executing_agent.agent_id,
        )
        if task.input_data.get("requires_approval") is not True:
            raise ValueError("publish tasks must require approval")
        submitted = submit_task(
            task,
            executing_agent,
            self.approval_manager,
            event_log=self.event_log,
        )
        if submitted.status is not TaskStatus.AWAITING_APPROVAL:
            raise ValueError(
                "publish tasks must wait for explicit human approval"
            )
        self._tasks[submitted.task_id] = submitted
        draft.set_approval_task_id(submitted.task_id)
        self._record(
            CONTENT_APPROVAL_REQUESTED,
            {
                "draft_id": draft.draft_id,
                "task_id": submitted.task_id,
                "status": draft.status.value,
                "task_status": submitted.status.value,
                "agent_id": executing_agent.agent_id,
            },
        )
        return submitted

    def publish_draft(
        self,
        draft_id: str,
        approval_task: Task,
        agent: Agent | None = None,
    ) -> PublishedContent:
        """Publish an approved draft after verifying M02 authorization."""
        executing_agent = self._resolve_agent(agent)
        draft = self.store.get_draft(draft_id)
        if not isinstance(approval_task, Task):
            raise TypeError("approval_task must be a Task")
        if draft.status not in {ContentStatus.IN_REVIEW, ContentStatus.APPROVED}:
            raise ValueError(
                "only in-review or approved drafts may be published"
            )
        if approval_task.task_type != CONTENT_PUBLISH:
            raise ValueError("approval_task must be a content_publish task")
        if draft.approval_task_id != approval_task.task_id:
            raise ValueError("approval_task does not match the draft")
        if approval_task.input_data.get("requires_approval") is not True:
            raise ValueError("publish tasks must require approval")
        if not self.approval_manager.can_execute(approval_task):
            raise ValueError(
                "publish task is not explicitly approved for execution"
            )
        if draft.status is ContentStatus.IN_REVIEW:
            draft.transition(ContentStatus.APPROVED)
        executed = self._run_approved_task(
            approval_task,
            executing_agent,
            already_submitted=True,
        )
        if executed.status is not TaskStatus.COMPLETED:
            raise ValueError(executed.error or "publication failed")
        published = self.store.get_published_for_draft(draft.draft_id)
        if published is None:
            raise ValueError("publication did not create a published snapshot")
        return published

    def archive_draft(self, draft_id: str) -> ContentDraft:
        """Archive a draft that is eligible for archival."""
        draft = self.store.get_draft(draft_id)
        draft.transition(ContentStatus.ARCHIVED)
        self._record(
            CONTENT_ARCHIVED,
            {
                "draft_id": draft.draft_id,
                "status": draft.status.value,
            },
        )
        return draft

    def list_drafts(
        self,
        status: ContentStatus | None = None,
        tag: str | None = None,
    ) -> tuple[ContentDraft, ...]:
        """Return working drafts only."""
        return self.store.list_drafts(status=status, tag=tag)

    def list_published(self) -> tuple[PublishedContent, ...]:
        """Return published snapshots only."""
        return self.store.list_published()

    def get_draft(self, draft_id: str) -> ContentDraft:
        """Return a working draft by ID."""
        return self.store.get_draft(draft_id)

    def get_task(self, task_id: str) -> Task:
        """Return a tracked content task by ID."""
        normalized = _validate_text(task_id, "task_id")
        try:
            return self._tasks[normalized]
        except KeyError:
            raise KeyError(f"unknown task ID: {normalized}") from None

    def _register_handlers(self) -> None:
        handlers = {
            CONTENT_REQUEST: self._handle_request,
            CONTENT_DRAFT: self._handle_draft,
            CONTENT_REVISE: self._handle_revise,
            CONTENT_PUBLISH: self._handle_publish,
        }
        for task_type, handler in handlers.items():
            if not self.task_executor.has_handler(task_type):
                self.task_executor.register_handler(task_type, handler)

    def _handle_request(self, task: Task) -> dict[str, Any]:
        draft_id = _validate_text(task.input_data.get("draft_id"), "draft_id")
        draft = self.store.get_draft(draft_id)
        return {
            "draft_id": draft.draft_id,
            "status": draft.status.value,
            "brief": draft.brief,
        }

    def _handle_draft(self, task: Task) -> dict[str, Any]:
        draft_id = _validate_text(task.input_data.get("draft_id"), "draft_id")
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.DRAFTING:
            raise ValueError("draft must be drafting to generate revision v1")
        generated = self._generate_text(draft)
        revision = ContentRevision(
            version=1,
            title=generated["title"],
            body=generated["body"],
            author=self.agent.agent_id,
            notes="generated",
            asset_ids=draft.asset_ids,
        )
        draft.add_revision(revision)
        draft.transition(ContentStatus.IN_REVIEW)
        self._record(
            CONTENT_DRAFTED,
            {
                "draft_id": draft.draft_id,
                "version": revision.version,
                "task_id": task.task_id,
                "status": draft.status.value,
            },
        )
        self._record(
            CONTENT_SUBMITTED_FOR_REVIEW,
            {
                "draft_id": draft.draft_id,
                "version": revision.version,
                "status": draft.status.value,
            },
        )
        return {
            "draft_id": draft.draft_id,
            "version": revision.version,
            "title": revision.title,
            "body": revision.body,
            "status": draft.status.value,
        }

    def _handle_revise(self, task: Task) -> dict[str, Any]:
        draft_id = _validate_text(task.input_data.get("draft_id"), "draft_id")
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.REVISION_REQUESTED:
            raise ValueError("draft must be awaiting revision")
        revision = ContentRevision(
            version=len(draft.revisions) + 1,
            title=_validate_text(task.input_data.get("title"), "title"),
            body=_validate_text(task.input_data.get("body"), "body"),
            author=_validate_text(task.input_data.get("author"), "author"),
            notes=task.input_data.get("notes", ""),
            asset_ids=draft.asset_ids,
        )
        draft.add_revision(revision)
        draft.transition(ContentStatus.IN_REVIEW)
        self._record(
            CONTENT_REVISED,
            {
                "draft_id": draft.draft_id,
                "version": revision.version,
                "task_id": task.task_id,
                "status": draft.status.value,
            },
        )
        return {
            "draft_id": draft.draft_id,
            "version": revision.version,
            "title": revision.title,
            "status": draft.status.value,
        }

    def _handle_publish(self, task: Task) -> dict[str, Any]:
        draft_id = _validate_text(task.input_data.get("draft_id"), "draft_id")
        draft = self.store.get_draft(draft_id)
        if draft.status is not ContentStatus.APPROVED:
            raise ValueError("draft must be approved before publication")
        if task.input_data.get("requires_approval") is not True:
            raise ValueError("publish tasks must require approval")
        record = self.approval_manager.get_decision(task.task_id)
        if record is None or record.decision is not ApprovalDecision.APPROVED:
            raise ValueError("publish task has no approval record")
        revision = draft.latest_revision()
        published = PublishedContent(
            publish_id=self._next_id("publish", "publish"),
            draft_id=draft.draft_id,
            published_version=revision.version,
            title=revision.title,
            body=revision.body,
            asset_ids=draft.asset_ids,
            approved_by=record.actor,
            approval_task_id=task.task_id,
        )
        self.store.add_published(published)
        draft.transition(ContentStatus.PUBLISHED)
        self._record(
            CONTENT_PUBLISHED,
            {
                "draft_id": draft.draft_id,
                "publish_id": published.publish_id,
                "published_version": published.published_version,
                "approval_task_id": published.approval_task_id,
                "approved_by": published.approved_by,
                "status": draft.status.value,
            },
        )
        return {
            "publish_id": published.publish_id,
            "draft_id": published.draft_id,
            "published_version": published.published_version,
            "status": draft.status.value,
        }

    def _generate_text(self, draft: ContentDraft) -> dict[str, str]:
        if self.draft_generator is not None:
            generated = self.draft_generator(draft)
            if not isinstance(generated, dict):
                raise TypeError("draft_generator must return a dictionary")
            return {
                "title": _validate_text(generated.get("title"), "title"),
                "body": _validate_text(generated.get("body"), "body"),
            }
        if self.llm_client is not None:
            prompt = (
                "Write a content draft as JSON with keys title and body. "
                f"Type: {draft.content_type}. Channel: {draft.channel}. "
                f"Brief: {draft.brief}"
            )
            response = self.llm_client.complete(
                prompt,
                request_id=f"content-{draft.draft_id}-v1",
            )
            return parse_generated_draft(
                response.text,
                fallback_title=f"{draft.content_type}: {draft.brief}",
            )
        return default_draft_generator(draft)

    def _run_approved_task(
        self,
        task: Task,
        agent: Agent,
        *,
        already_submitted: bool = False,
    ) -> Task:
        if not already_submitted:
            submitted = submit_task(
                task,
                agent,
                self.approval_manager,
                event_log=self.event_log,
            )
        else:
            submitted = task
        if submitted.status is not TaskStatus.APPROVED:
            raise ValueError("only approved content tasks may execute")
        self._tasks[submitted.task_id] = submitted
        self.task_queue.enqueue(submitted, agent)
        claimed = self.task_queue.claim_next()
        if claimed is None or claimed.task_id != submitted.task_id:
            raise ValueError("content task could not be claimed for execution")
        return self.task_executor.execute(claimed, agent)

    def _resolve_agent(self, agent: Agent | None) -> Agent:
        executing_agent = self.agent if agent is None else agent
        if not isinstance(executing_agent, Agent):
            raise TypeError("agent must be an Agent")
        return executing_agent

    def _require_editable(self, draft: ContentDraft) -> None:
        if draft.status in {
            ContentStatus.PUBLISHED,
            ContentStatus.REJECTED,
            ContentStatus.ARCHIVED,
        }:
            raise ValueError("draft is not editable")

    def _next_id(self, kind: str, prefix: str) -> str:
        self._id_counters[kind] += 1
        return f"{prefix}-{self._id_counters[kind]:03d}"

    def _record(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_log is None:
            return
        self.event_log.record(event_type, payload)
