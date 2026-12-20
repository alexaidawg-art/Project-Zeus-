Project Zeus: M05 Technical Specification

Milestone: Content Studio
Version: 0.2
Status: Proposed for approval
Dependency: Connectome Core v0.1, Agent and Task Execution Core (M02), Replaceable LLM Interface (M03), and Mobile-Friendly Zeus Dashboard (M04)

1. Objective

Add a controlled creative workspace for requesting, drafting, reviewing, revising, and publishing content.

Content Studio is a deterministic workflow layer. It organizes assets and drafts, records review decisions, and publishes only after explicit human approval. Optional language-model output is treated as untrusted draft text. Publishing is never automatic.

2. Scope and non-goals

In scope:

- A written M05 implementation specification.
- Content data models with an enforced lifecycle.
- Separate in-memory registries for drafts and published snapshots.
- Asset registration, tagging, and draft attachment.
- Content task definitions that reuse M02 Task, Agent, ApprovalManager, TaskQueue, TaskExecutor, and EventLog.
- Deterministic template or callable draft generation.
- Optional M03 LLMClient plus MockProvider offline draft generation.
- Review, revision, rejection, approval, and explicit publication.
- EventLog recording of content activity.
- Automated unit and end-to-end tests.

Out of scope:

- Unapproved or automatic publishing.
- Unrestricted social-account access or live social APIs.
- Paid content services.
- Real LLM provider adapters, credentials, or network calls.
- Shopify writes, cloud scheduling, and dashboard UI changes.
- New runtime dependencies.
- Edits to Connectome Core files.

3. Core components

ContentStatus

Supported lifecycle states:

- REQUESTED
- DRAFTING
- IN_REVIEW
- REVISION_REQUESTED
- APPROVED
- PUBLISHED
- REJECTED
- ARCHIVED

Invalid state transitions must be rejected. Status is a read-only property backed by private `_status`, matching the M02 Task lock. Direct assignment such as `draft.status = ContentStatus.PUBLISHED` must fail.

ContentAsset

Immutable asset metadata.

Required fields:

- asset_id
- name
- asset_type
- uri_or_path
- tags
- metadata
- created_at

Assets are strictly validated. Secret, credential, token, password, and API-key fields are rejected.

ContentRevision

Immutable versioned snapshot of draft text.

Required fields:

- version
- title
- body
- author
- notes
- asset_ids
- created_at

Versions start at 1 and increase by one. Earlier revisions cannot be mutated.

ContentDraft

Mutable working record for unpublished content.

Required fields:

- draft_id
- content_type
- channel
- status
- revisions
- asset_ids
- review_notes
- approval_task_id
- tags
- brief

A new draft starts in REQUESTED. Revisions are stored as an ordered tuple of immutable ContentRevision values.

PublishedContent

Immutable published snapshot stored only in the published registry.

Required fields:

- publish_id
- draft_id
- published_version
- title
- body
- asset_ids
- approved_by
- approval_task_id
- published_at

ContentStudio

Workflow engine responsible for:

- Holding ApprovalManager, TaskQueue, TaskExecutor, EventLog, and an authorized content agent.
- Registering content task handlers.
- Running request, draft, review, revision, approval, and publish operations.
- Keeping drafts and published snapshots in separate stores.
- Recording content activity on the existing EventLog.

create_content_agent()

Returns a bounded agent authorized only for content task types:

- content_request
- content_draft
- content_revise
- content_publish

4. Draft and published separation

Drafts and published content occupy separate registries.

Rules:

- Editing, revising, rejecting, or reviewing a draft never mutates a PublishedContent record.
- Unpublished drafts never appear in published listings.
- list_drafts() returns draft records only.
- list_published() returns immutable published snapshots only.
- Publication copies the approved revision into a new PublishedContent record. Later draft inspection cannot rewrite that snapshot.
- A published draft cannot receive new revisions.

5. Content lifecycle

Allowed transitions:

- REQUESTED -> DRAFTING, REJECTED, ARCHIVED
- DRAFTING -> IN_REVIEW, REJECTED
- IN_REVIEW -> REVISION_REQUESTED, APPROVED, REJECTED, ARCHIVED
- REVISION_REQUESTED -> IN_REVIEW, REJECTED, ARCHIVED
- APPROVED -> PUBLISHED, ARCHIVED
- PUBLISHED -> ARCHIVED
- REJECTED -> ARCHIVED
- ARCHIVED -> none

Illegal jumps include DRAFTING -> PUBLISHED, IN_REVIEW -> PUBLISHED, REVISION_REQUESTED -> PUBLISHED, and REJECTED -> PUBLISHED.

Workflow:

1. request_content() creates a draft in REQUESTED and records content_requested.
2. generate_draft() moves REQUESTED -> DRAFTING, executes an M02 content_draft task, appends revision v1, then moves DRAFTING -> IN_REVIEW.
3. request_revision() moves IN_REVIEW -> REVISION_REQUESTED and stores reviewer feedback.
4. submit_revision() appends the next immutable revision and returns the draft to IN_REVIEW.
5. reject_draft() moves an eligible draft to REJECTED. Rejected drafts cannot be published.
6. request_publish_approval() creates an M02 content_publish task with requires_approval=True and submits it through ApprovalManager. The task enters AWAITING_APPROVAL. The draft remains IN_REVIEW.
7. A human approves or rejects that task through ApprovalManager.
8. publish_draft() requires the draft to be IN_REVIEW or APPROVED, requires ApprovalManager.can_execute() on the approved publish task, then enqueues and executes the task. The draft moves IN_REVIEW -> APPROVED -> PUBLISHED, or APPROVED -> PUBLISHED. An immutable PublishedContent record is stored separately.

Publication never occurs during request, draft generation, review, revision, or approval submission.

6. M02 task and approval integration

Content Studio must reuse the existing M02 infrastructure. It must not introduce a parallel task or approval system.

Task builders:

- content_request
- content_draft
- content_revise
- content_publish

content_publish always sets requires_approval=True in task input_data. ContentStudio refuses an ApprovalManager that auto-approves content_publish.

Non-publishing content tasks may be auto-approved so drafting can execute through TaskExecutor without treating publication as automatic.

Registered TaskExecutor handlers:

- content_request records the request.
- content_draft generates revision v1 from a deterministic generator or optional LLMClient.
- content_revise appends a later revision.
- content_publish creates the published snapshot after approval gates succeed.

Execution path for generation and publication:

1. Build a Task assigned to the content agent.
2. Submit it through submit_task() and ApprovalManager.
3. After the task is APPROVED, enqueue it on TaskQueue.
4. Claim it from TaskQueue.
5. Execute it through TaskExecutor.

Unauthorized agents, unapproved tasks, and unregistered handlers cannot execute.

7. Draft generation

Generation is deterministic by default.

Supported sources:

- A built-in template generator.
- A caller-supplied callable that returns title and body.
- An optional M03 LLMClient. Tests use MockProvider and remain offline.

Language-model output is untrusted. Content Studio accepts either non-empty plain text or a JSON object with string title and body. Empty, malformed, or incomplete model output fails the draft task and does not publish content.

The Connectome Core remains independent of LLM providers. Content Studio may call LLMClient; Connectome files are not modified.

8. Review and revision

Reviewers may:

- Request revision with non-empty feedback.
- Reject a draft with a non-empty reason.
- Approve publication only through the M02 ApprovalManager.

Revision rules:

- Only IN_REVIEW drafts may receive a revision request.
- Only REVISION_REQUESTED drafts may submit a new revision.
- Each submitted revision is a new immutable ContentRevision.
- After submission, the draft returns to IN_REVIEW.
- Rejected, published, and archived drafts cannot be revised or published.

9. Publication gates

publish_draft() must verify all of the following before creating PublishedContent:

- The draft exists.
- The draft status is IN_REVIEW or APPROVED.
- The draft is not REJECTED, REVISION_REQUESTED, REQUESTED, DRAFTING, PUBLISHED, or ARCHIVED.
- The supplied approval task is the draft's content_publish task.
- The task input_data requires_approval flag is True.
- ApprovalManager.can_execute(approval_task) is True.
- The executing agent is authorized for content_publish.

Unapproved, awaiting-approval, in-review without approval, revision-requested, and rejected drafts cannot be published.

Approval of a publish task does not itself publish. An explicit publish_draft() call is still required.

10. Event logging

When an EventLog is attached, Content Studio records:

- content_requested
- content_drafted
- content_submitted_for_review
- content_revision_requested
- content_revised
- content_rejected
- content_approval_requested
- content_published
- content_asset_registered
- content_asset_attached
- content_archived

Events include draft, asset, task, and agent identifiers when those values are available. Existing M02 task lifecycle events continue to be recorded by ApprovalManager, TaskQueue, and TaskExecutor.

11. Testing requirements

Tests must cover:

- ContentStatus transitions, including illegal jumps.
- Direct status assignment rejection.
- ContentAsset, ContentRevision, ContentDraft, and PublishedContent validation.
- Immutable revisions.
- Asset registration, tagging, listing, and attachment.
- Secret-like asset field rejection.
- Draft and published registry separation.
- Request, generate, review, revise, reject, approval, and publish operations.
- M02 task submission, queueing, and execution for content tasks.
- M03 MockProvider offline draft generation.
- EventLog recording.
- Publication blocked for unapproved, awaiting-approval, revision-requested, and rejected drafts.
- Confirmation that drafting and approval request never auto-publish.
- Existing M01, M02, M03, and M04 regression tests.

All tests must run offline.

12. Architecture constraints

- Preserve the existing Connectome Core. Do not edit connectome.py, models.py, activation.py, learning.py, consolidation.py, networkx_store.py, proposal.py, config.py, or event_log.py.
- Use Task, Agent, ApprovalManager, TaskQueue, TaskExecutor, EventLog, LLMClient, and MockProvider only through their existing public APIs.
- Keep runtime dependencies limited to networkx>=3.4.
- Do not introduce LLM SDKs, HTTP clients, social APIs, or other runtime dependencies.
- Do not commit credentials or secrets.
- Keep reasoning, validation, approval, and publication separate.
- Do not auto-publish.

13. Acceptance criteria

M05 is complete when:

1. Content can be requested, drafted, reviewed, and approved.
2. Drafts remain separate from published content.
3. Publishing is not automatic.
4. Content tasks use the same task and approval infrastructure.
5. Content activity is recorded.
6. Unapproved and rejected drafts cannot be published.
7. Optional MockProvider generation runs without network access.
8. Automated tests cover all critical paths.
9. Ruff, mypy, and pytest pass.
10. Coverage remains at least 90 percent.
11. Existing M01, M02, M03, and M04 functionality remains intact.

14. Implementation policy

M05 will be implemented as content models, separate draft and published registries, and a ContentStudio workflow that reuses M02 execution and M03 offline generation.

No social publishing adapter, credential flow, or paid content service is introduced in this milestone.

No M06 Shopify work begins until M05 is complete and approved.

---

End of M05 Technical Specification
