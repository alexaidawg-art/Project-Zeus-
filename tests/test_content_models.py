"""Tests for content models, lifecycle locks, and registry separation."""

from datetime import UTC, datetime

import pytest

from zeus.content_models import (
    ContentAsset,
    ContentDraft,
    ContentRevision,
    ContentStatus,
    ContentStore,
    PublishedContent,
)


def make_asset(**overrides: object) -> ContentAsset:
    values: dict[str, object] = {
        "asset_id": "asset-001",
        "name": "Hero image",
        "asset_type": "image",
        "uri_or_path": "assets/hero.png",
        "tags": ("launch", "hero"),
        "metadata": {"width": 1200},
    }
    values.update(overrides)
    return ContentAsset(**values)  # type: ignore[arg-type]


def make_revision(**overrides: object) -> ContentRevision:
    values: dict[str, object] = {
        "version": 1,
        "title": "Launch post",
        "body": "Hello from Zeus.",
        "author": "content",
        "notes": "v1",
        "asset_ids": ("asset-001",),
    }
    values.update(overrides)
    return ContentRevision(**values)  # type: ignore[arg-type]


def make_draft(**overrides: object) -> ContentDraft:
    values: dict[str, object] = {
        "draft_id": "draft-001",
        "content_type": "social_post",
        "channel": "internal",
        "brief": "Announce the launch",
        "tags": ("launch",),
    }
    values.update(overrides)
    return ContentDraft(**values)  # type: ignore[arg-type]


def make_published(**overrides: object) -> PublishedContent:
    values: dict[str, object] = {
        "publish_id": "publish-001",
        "draft_id": "draft-001",
        "published_version": 1,
        "title": "Launch post",
        "body": "Hello from Zeus.",
        "asset_ids": ("asset-001",),
        "approved_by": "alex",
        "approval_task_id": "content_publish-draft-001",
    }
    values.update(overrides)
    return PublishedContent(**values)  # type: ignore[arg-type]


def test_content_status_values() -> None:
    assert ContentStatus.REQUESTED.value == "requested"
    assert ContentStatus.PUBLISHED.value == "published"
    assert ContentStatus.ARCHIVED.value == "archived"


def test_asset_creation_normalizes_tags_and_timestamp() -> None:
    created = datetime(2026, 12, 20, tzinfo=UTC)
    asset = make_asset(created_at=created, tags=["launch", "launch", "hero"])

    assert asset.tags == ("launch", "hero")
    assert asset.created_at == created
    assert asset.metadata == {"width": 1200}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("asset_id", ""),
        ("name", " "),
        ("asset_type", ""),
        ("uri_or_path", " "),
    ],
)
def test_asset_rejects_empty_required_text(field: str, value: str) -> None:
    with pytest.raises(ValueError):
        make_asset(**{field: value})


def test_asset_rejects_secret_metadata_and_names() -> None:
    with pytest.raises(ValueError, match="secret"):
        make_asset(metadata={"api_key": "nope"})
    with pytest.raises(ValueError, match="secret"):
        make_asset(name="password-file")
    with pytest.raises(TypeError):
        make_asset(metadata=["not", "a", "dict"])
    with pytest.raises(ValueError):
        make_asset(metadata={"": "x"})


def test_asset_rejects_invalid_tags_and_naive_timestamp() -> None:
    with pytest.raises(TypeError):
        make_asset(tags="launch")
    with pytest.raises(ValueError):
        make_asset(tags=[" "])
    with pytest.raises(ValueError):
        make_asset(created_at=datetime(2026, 12, 20))
    with pytest.raises(TypeError):
        make_asset(created_at="now")


def test_revision_is_immutable_and_validated() -> None:
    revision = make_revision()

    with pytest.raises(AttributeError):
        revision.title = "mutated"  # type: ignore[misc]

    with pytest.raises(TypeError):
        make_revision(version=True)
    with pytest.raises(ValueError):
        make_revision(version=0)
    with pytest.raises(ValueError):
        make_revision(title="")
    with pytest.raises(TypeError):
        make_revision(notes=1)
    with pytest.raises(TypeError):
        make_revision(asset_ids="asset-001")
    with pytest.raises(ValueError):
        make_revision(created_at=datetime(2026, 12, 20))


def test_draft_starts_requested_and_locks_status() -> None:
    draft = make_draft()

    assert draft.status is ContentStatus.REQUESTED
    assert draft.revisions == ()
    assert draft.asset_ids == ()
    assert draft.review_notes == ()
    assert draft.approval_task_id is None

    with pytest.raises(AttributeError):
        draft.status = ContentStatus.PUBLISHED  # type: ignore[misc]


def test_draft_rejects_non_requested_initial_status() -> None:
    with pytest.raises(ValueError, match="REQUESTED"):
        make_draft(status=ContentStatus.IN_REVIEW)
    with pytest.raises(TypeError):
        make_draft(status="requested")
    with pytest.raises(ValueError):
        make_draft(brief="")
    with pytest.raises(ValueError):
        make_draft(created_at=datetime(2026, 12, 20))


def test_legal_content_transitions() -> None:
    draft = make_draft()
    draft.transition(ContentStatus.DRAFTING)
    draft.transition(ContentStatus.IN_REVIEW)
    draft.transition(ContentStatus.REVISION_REQUESTED)
    draft.transition(ContentStatus.IN_REVIEW)
    draft.transition(ContentStatus.APPROVED)
    draft.transition(ContentStatus.PUBLISHED)
    draft.transition(ContentStatus.ARCHIVED)

    assert draft.status is ContentStatus.ARCHIVED


@pytest.mark.parametrize(
    ("start", "illegal"),
    [
        (ContentStatus.REQUESTED, ContentStatus.PUBLISHED),
        (ContentStatus.DRAFTING, ContentStatus.PUBLISHED),
        (ContentStatus.IN_REVIEW, ContentStatus.PUBLISHED),
        (ContentStatus.REVISION_REQUESTED, ContentStatus.PUBLISHED),
        (ContentStatus.REJECTED, ContentStatus.PUBLISHED),
        (ContentStatus.REQUESTED, ContentStatus.IN_REVIEW),
        (ContentStatus.APPROVED, ContentStatus.IN_REVIEW),
    ],
)
def test_illegal_content_transitions(
    start: ContentStatus,
    illegal: ContentStatus,
) -> None:
    draft = make_draft()
    path = {
        ContentStatus.REQUESTED: (),
        ContentStatus.DRAFTING: (ContentStatus.DRAFTING,),
        ContentStatus.IN_REVIEW: (
            ContentStatus.DRAFTING,
            ContentStatus.IN_REVIEW,
        ),
        ContentStatus.REVISION_REQUESTED: (
            ContentStatus.DRAFTING,
            ContentStatus.IN_REVIEW,
            ContentStatus.REVISION_REQUESTED,
        ),
        ContentStatus.REJECTED: (ContentStatus.REJECTED,),
        ContentStatus.APPROVED: (
            ContentStatus.DRAFTING,
            ContentStatus.IN_REVIEW,
            ContentStatus.APPROVED,
        ),
    }
    for status in path[start]:
        draft.transition(status)

    with pytest.raises(ValueError, match="Invalid content transition"):
        draft.transition(illegal)


def test_transition_rejects_non_status() -> None:
    draft = make_draft()
    with pytest.raises(TypeError):
        draft.transition("drafting")  # type: ignore[arg-type]


def test_revisions_are_append_only_and_ordered() -> None:
    draft = make_draft()
    first = make_revision(version=1)
    second = make_revision(version=2, title="Launch post v2")

    draft.add_revision(first)
    draft.add_revision(second)

    assert draft.revisions == (first, second)
    assert draft.latest_revision() is second
    with pytest.raises(ValueError, match="version must be 3"):
        draft.add_revision(make_revision(version=4))
    with pytest.raises(TypeError):
        draft.add_revision("nope")  # type: ignore[arg-type]


def test_latest_revision_requires_existing_revision() -> None:
    with pytest.raises(ValueError, match="no revisions"):
        make_draft().latest_revision()


def test_draft_asset_and_review_helpers() -> None:
    draft = make_draft()
    draft.attach_asset("asset-001")
    draft.add_review_note("Looks good")
    draft.set_approval_task_id("content_publish-draft-001")

    assert draft.asset_ids == ("asset-001",)
    assert draft.review_notes == ("Looks good",)
    assert draft.approval_task_id == "content_publish-draft-001"

    with pytest.raises(ValueError, match="already attached"):
        draft.attach_asset("asset-001")
    with pytest.raises(ValueError, match="approval already requested"):
        draft.set_approval_task_id("other-task")
    with pytest.raises(ValueError):
        draft.add_review_note(" ")


def test_published_content_is_immutable_and_validated() -> None:
    published = make_published()

    with pytest.raises(AttributeError):
        published.title = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        make_published(published_version=True)
    with pytest.raises(ValueError):
        make_published(published_version=0)
    with pytest.raises(ValueError):
        make_published(approved_by="")
    with pytest.raises(ValueError):
        make_published(published_at=datetime(2026, 12, 20))


def test_store_keeps_drafts_and_published_separate() -> None:
    store = ContentStore()
    asset = store.add_asset(make_asset())
    draft = store.add_draft(make_draft())
    draft.transition(ContentStatus.DRAFTING)
    draft.transition(ContentStatus.IN_REVIEW)
    draft.transition(ContentStatus.APPROVED)
    published = store.add_published(make_published())

    assert store.get_asset("asset-001") is asset
    assert store.list_assets(tag="hero") == (asset,)
    assert store.list_assets(asset_type="image") == (asset,)
    assert store.list_assets(tag="missing") == ()
    assert store.list_drafts() == (draft,)
    assert store.list_published() == (published,)
    assert store.get_published("publish-001") is published
    assert store.get_published_for_draft("draft-001") is published
    assert store.get_published_for_draft("missing") is None
    assert all(
        not isinstance(item, PublishedContent) for item in store.list_drafts()
    )
    assert all(
        not isinstance(item, ContentDraft) for item in store.list_published()
    )


def test_store_filters_drafts_and_rejects_duplicates() -> None:
    store = ContentStore()
    first = store.add_draft(make_draft())
    second = store.add_draft(
        make_draft(draft_id="draft-002", tags=("other",), brief="Second")
    )
    first.transition(ContentStatus.DRAFTING)

    assert store.list_drafts(status=ContentStatus.DRAFTING) == (first,)
    assert store.list_drafts(tag="other") == (second,)
    with pytest.raises(ValueError, match="duplicate draft"):
        store.add_draft(make_draft())
    store.add_asset(make_asset())
    with pytest.raises(ValueError, match="duplicate asset"):
        store.add_asset(make_asset())
    with pytest.raises(KeyError):
        store.get_draft("missing")
    with pytest.raises(KeyError):
        store.get_asset("missing")
    with pytest.raises(KeyError):
        store.get_published("missing")
    with pytest.raises(TypeError):
        store.list_drafts(status="requested")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        store.add_draft("nope")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        store.add_asset("nope")  # type: ignore[arg-type]


def test_store_rejects_invalid_publication() -> None:
    store = ContentStore()
    store.add_draft(make_draft())
    published = make_published()
    store.add_published(published)

    with pytest.raises(ValueError, match="duplicate publish"):
        store.add_published(published)
    with pytest.raises(ValueError, match="already published"):
        store.add_published(make_published(publish_id="publish-002"))
    with pytest.raises(ValueError, match="unknown draft"):
        store.add_published(
            make_published(publish_id="publish-003", draft_id="draft-999")
        )
    with pytest.raises(TypeError):
        store.add_published("nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.list_assets(tag=" ")
    with pytest.raises(ValueError):
        store.list_drafts(tag=" ")
