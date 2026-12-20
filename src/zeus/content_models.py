"""Content models, lifecycle rules, and draft/published registries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

SECRET_FIELD_FRAGMENTS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "credential",
    "api_key",
    "apikey",
    "authorization",
    "private_key",
    "access_key",
)


class ContentStatus(str, Enum):
    """Supported states in the content studio lifecycle."""

    REQUESTED = "requested"
    DRAFTING = "drafting"
    IN_REVIEW = "in_review"
    REVISION_REQUESTED = "revision_requested"
    APPROVED = "approved"
    PUBLISHED = "published"
    REJECTED = "rejected"
    ARCHIVED = "archived"


_ALLOWED_TRANSITIONS: dict[ContentStatus, frozenset[ContentStatus]] = {
    ContentStatus.REQUESTED: frozenset(
        {
            ContentStatus.DRAFTING,
            ContentStatus.REJECTED,
            ContentStatus.ARCHIVED,
        }
    ),
    ContentStatus.DRAFTING: frozenset(
        {ContentStatus.IN_REVIEW, ContentStatus.REJECTED}
    ),
    ContentStatus.IN_REVIEW: frozenset(
        {
            ContentStatus.REVISION_REQUESTED,
            ContentStatus.APPROVED,
            ContentStatus.REJECTED,
            ContentStatus.ARCHIVED,
        }
    ),
    ContentStatus.REVISION_REQUESTED: frozenset(
        {
            ContentStatus.IN_REVIEW,
            ContentStatus.REJECTED,
            ContentStatus.ARCHIVED,
        }
    ),
    ContentStatus.APPROVED: frozenset(
        {ContentStatus.PUBLISHED, ContentStatus.ARCHIVED}
    ),
    ContentStatus.PUBLISHED: frozenset({ContentStatus.ARCHIVED}),
    ContentStatus.REJECTED: frozenset({ContentStatus.ARCHIVED}),
    ContentStatus.ARCHIVED: frozenset(),
}

_UNSET: Any = object()


def _validate_text(value: object, field_name: str) -> str:
    """Ensure a required text field contains non-whitespace text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_optional_text(value: object, field_name: str) -> str:
    """Ensure an optional text field is a string."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    return value


def _normalize_timestamp(value: object, field_name: str) -> datetime:
    """Validate a timezone-aware timestamp and normalize it to UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


def _is_secret_field_name(name: str) -> bool:
    """Return whether a field name looks like a secret or credential."""
    lowered = name.lower()
    return any(fragment in lowered for fragment in SECRET_FIELD_FRAGMENTS)


def _normalize_tags(value: object, field_name: str = "tags") -> tuple[str, ...]:
    """Validate tags and return a stable unique tuple."""
    if isinstance(value, str) or not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError(f"{field_name} must be a list, tuple, set, or frozenset")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        tag = _validate_text(item, field_name)
        if tag not in seen:
            normalized.append(tag)
            seen.add(tag)
    return tuple(normalized)


def _normalize_asset_ids(
    value: object,
    field_name: str = "asset_ids",
) -> tuple[str, ...]:
    """Validate asset identifiers and return a stable unique tuple."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be a list or tuple")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        asset_id = _validate_text(item, field_name)
        if asset_id not in seen:
            normalized.append(asset_id)
            seen.add(asset_id)
    return tuple(normalized)


def _copy_public_mapping(value: object, field_name: str) -> dict[str, Any]:
    """Copy a mapping after rejecting secret-like keys."""
    if not isinstance(value, dict):
        raise TypeError(f"{field_name} must be a dictionary")
    copied: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if _is_secret_field_name(key):
            raise ValueError(f"{field_name} must not contain secret fields")
        copied[key] = item
    return copied


@dataclass(frozen=True)
class ContentAsset:
    """Immutable metadata for one registered content asset."""

    asset_id: str
    name: str
    asset_type: str
    uri_or_path: str
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        object.__setattr__(self, "asset_id", _validate_text(self.asset_id, "asset_id"))
        object.__setattr__(self, "name", _validate_text(self.name, "name"))
        object.__setattr__(
            self,
            "asset_type",
            _validate_text(self.asset_type, "asset_type"),
        )
        object.__setattr__(
            self,
            "uri_or_path",
            _validate_text(self.uri_or_path, "uri_or_path"),
        )
        if _is_secret_field_name(self.name) or _is_secret_field_name(self.asset_type):
            raise ValueError("asset fields must not contain secret identifiers")
        object.__setattr__(self, "tags", _normalize_tags(self.tags))
        object.__setattr__(
            self,
            "metadata",
            _copy_public_mapping(self.metadata, "metadata"),
        )
        object.__setattr__(
            self,
            "created_at",
            _normalize_timestamp(self.created_at, "created_at"),
        )


@dataclass(frozen=True)
class ContentRevision:
    """Immutable versioned snapshot of draft title and body text."""

    version: int
    title: str
    body: str
    author: str
    notes: str = ""
    asset_ids: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise TypeError("version must be an integer")
        if self.version < 1:
            raise ValueError("version must be at least 1")
        object.__setattr__(self, "title", _validate_text(self.title, "title"))
        object.__setattr__(self, "body", _validate_text(self.body, "body"))
        object.__setattr__(self, "author", _validate_text(self.author, "author"))
        object.__setattr__(
            self,
            "notes",
            _validate_optional_text(self.notes, "notes"),
        )
        object.__setattr__(
            self,
            "asset_ids",
            _normalize_asset_ids(self.asset_ids),
        )
        object.__setattr__(
            self,
            "created_at",
            _normalize_timestamp(self.created_at, "created_at"),
        )


class ContentDraft:
    """Working content record with a locked lifecycle and immutable revisions."""

    def __init__(
        self,
        draft_id: str,
        content_type: str,
        channel: str,
        brief: str,
        *,
        tags: tuple[str, ...] | list[str] = (),
        created_at: datetime = _UNSET,
        status: ContentStatus = ContentStatus.REQUESTED,
    ) -> None:
        self.draft_id = _validate_text(draft_id, "draft_id")
        self.content_type = _validate_text(content_type, "content_type")
        self.channel = _validate_text(channel, "channel")
        self.brief = _validate_text(brief, "brief")
        self.tags = _normalize_tags(tags)
        self.created_at = _normalize_timestamp(
            datetime.now(UTC) if created_at is _UNSET else created_at,
            "created_at",
        )
        if not isinstance(status, ContentStatus):
            raise TypeError("status must be a ContentStatus")
        if status is not ContentStatus.REQUESTED:
            raise ValueError("status must be ContentStatus.REQUESTED")
        self._status: ContentStatus = status
        self._revisions: list[ContentRevision] = []
        self._asset_ids: list[str] = []
        self.review_notes: tuple[str, ...] = ()
        self.approval_task_id: str | None = None

    @property
    def status(self) -> ContentStatus:
        """Return the current lifecycle state."""
        return self._status

    @property
    def revisions(self) -> tuple[ContentRevision, ...]:
        """Return ordered immutable revisions."""
        return tuple(self._revisions)

    @property
    def asset_ids(self) -> tuple[str, ...]:
        """Return attached asset identifiers."""
        return tuple(self._asset_ids)

    def latest_revision(self) -> ContentRevision:
        """Return the newest revision or raise if none exists."""
        if not self._revisions:
            raise ValueError(f"draft has no revisions: {self.draft_id}")
        return self._revisions[-1]

    def transition(self, new_status: ContentStatus) -> None:
        """Move the draft to an explicitly permitted lifecycle state."""
        if not isinstance(new_status, ContentStatus):
            raise TypeError("new_status must be a ContentStatus")
        allowed = _ALLOWED_TRANSITIONS[self._status]
        if new_status not in allowed:
            raise ValueError(
                "Invalid content transition: "
                f"{self._status.value} -> {new_status.value}"
            )
        self._status = new_status

    def add_revision(self, revision: ContentRevision) -> None:
        """Append the next immutable revision."""
        if not isinstance(revision, ContentRevision):
            raise TypeError("revision must be a ContentRevision")
        expected = len(self._revisions) + 1
        if revision.version != expected:
            raise ValueError(
                f"revision version must be {expected}, got {revision.version}"
            )
        self._revisions.append(revision)

    def attach_asset(self, asset_id: str) -> None:
        """Attach a registered asset identifier to this draft."""
        normalized = _validate_text(asset_id, "asset_id")
        if normalized in self._asset_ids:
            raise ValueError(f"asset already attached: {normalized}")
        self._asset_ids.append(normalized)

    def add_review_note(self, note: str) -> None:
        """Append a reviewer note."""
        self.review_notes = (*self.review_notes, _validate_text(note, "note"))

    def set_approval_task_id(self, task_id: str) -> None:
        """Record the M02 publish-approval task identifier."""
        if self.approval_task_id is not None:
            raise ValueError(
                f"approval already requested: {self.draft_id}"
            )
        self.approval_task_id = _validate_text(task_id, "task_id")


@dataclass(frozen=True)
class PublishedContent:
    """Immutable published snapshot stored apart from working drafts."""

    publish_id: str
    draft_id: str
    published_version: int
    title: str
    body: str
    asset_ids: tuple[str, ...]
    approved_by: str
    approval_task_id: str
    published_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "publish_id",
            _validate_text(self.publish_id, "publish_id"),
        )
        object.__setattr__(self, "draft_id", _validate_text(self.draft_id, "draft_id"))
        if isinstance(self.published_version, bool) or not isinstance(
            self.published_version, int
        ):
            raise TypeError("published_version must be an integer")
        if self.published_version < 1:
            raise ValueError("published_version must be at least 1")
        object.__setattr__(self, "title", _validate_text(self.title, "title"))
        object.__setattr__(self, "body", _validate_text(self.body, "body"))
        object.__setattr__(
            self,
            "asset_ids",
            _normalize_asset_ids(self.asset_ids),
        )
        object.__setattr__(
            self,
            "approved_by",
            _validate_text(self.approved_by, "approved_by"),
        )
        object.__setattr__(
            self,
            "approval_task_id",
            _validate_text(self.approval_task_id, "approval_task_id"),
        )
        object.__setattr__(
            self,
            "published_at",
            _normalize_timestamp(self.published_at, "published_at"),
        )


class ContentStore:
    """Separate registries for assets, working drafts, and published snapshots."""

    def __init__(self) -> None:
        self._assets: dict[str, ContentAsset] = {}
        self._drafts: dict[str, ContentDraft] = {}
        self._published: dict[str, PublishedContent] = {}
        self._published_by_draft: dict[str, str] = {}

    def add_asset(self, asset: ContentAsset) -> ContentAsset:
        """Register an immutable asset."""
        if not isinstance(asset, ContentAsset):
            raise TypeError("asset must be a ContentAsset")
        if asset.asset_id in self._assets:
            raise ValueError(f"duplicate asset ID: {asset.asset_id}")
        self._assets[asset.asset_id] = asset
        return asset

    def get_asset(self, asset_id: str) -> ContentAsset:
        """Return a registered asset by ID."""
        normalized = _validate_text(asset_id, "asset_id")
        try:
            return self._assets[normalized]
        except KeyError:
            raise KeyError(f"unknown asset ID: {normalized}") from None

    def list_assets(
        self,
        tag: str | None = None,
        asset_type: str | None = None,
    ) -> tuple[ContentAsset, ...]:
        """Return registered assets, optionally filtered by tag or type."""
        if tag is not None:
            tag = _validate_text(tag, "tag")
        if asset_type is not None:
            asset_type = _validate_text(asset_type, "asset_type")
        assets = []
        for asset in self._assets.values():
            if tag is not None and tag not in asset.tags:
                continue
            if asset_type is not None and asset.asset_type != asset_type:
                continue
            assets.append(asset)
        return tuple(assets)

    def add_draft(self, draft: ContentDraft) -> ContentDraft:
        """Store a new working draft."""
        if not isinstance(draft, ContentDraft):
            raise TypeError("draft must be a ContentDraft")
        if draft.draft_id in self._drafts:
            raise ValueError(f"duplicate draft ID: {draft.draft_id}")
        self._drafts[draft.draft_id] = draft
        return draft

    def get_draft(self, draft_id: str) -> ContentDraft:
        """Return a working draft by ID."""
        normalized = _validate_text(draft_id, "draft_id")
        try:
            return self._drafts[normalized]
        except KeyError:
            raise KeyError(f"unknown draft ID: {normalized}") from None

    def list_drafts(
        self,
        status: ContentStatus | None = None,
        tag: str | None = None,
    ) -> tuple[ContentDraft, ...]:
        """Return working drafts. Published snapshots are never included."""
        if status is not None and not isinstance(status, ContentStatus):
            raise TypeError("status must be a ContentStatus or None")
        if tag is not None:
            tag = _validate_text(tag, "tag")
        drafts = []
        for draft in self._drafts.values():
            if status is not None and draft.status is not status:
                continue
            if tag is not None and tag not in draft.tags:
                continue
            drafts.append(draft)
        return tuple(drafts)

    def add_published(self, published: PublishedContent) -> PublishedContent:
        """Store an immutable published snapshot in the published registry."""
        if not isinstance(published, PublishedContent):
            raise TypeError("published must be a PublishedContent")
        if published.publish_id in self._published:
            raise ValueError(f"duplicate publish ID: {published.publish_id}")
        if published.draft_id in self._published_by_draft:
            raise ValueError(
                f"draft already published: {published.draft_id}"
            )
        if published.draft_id not in self._drafts:
            raise ValueError(
                f"cannot publish unknown draft: {published.draft_id}"
            )
        self._published[published.publish_id] = published
        self._published_by_draft[published.draft_id] = published.publish_id
        return published

    def get_published(self, publish_id: str) -> PublishedContent:
        """Return a published snapshot by publish ID."""
        normalized = _validate_text(publish_id, "publish_id")
        try:
            return self._published[normalized]
        except KeyError:
            raise KeyError(f"unknown publish ID: {normalized}") from None

    def get_published_for_draft(self, draft_id: str) -> PublishedContent | None:
        """Return the published snapshot for a draft, if one exists."""
        normalized = _validate_text(draft_id, "draft_id")
        publish_id = self._published_by_draft.get(normalized)
        if publish_id is None:
            return None
        return self._published[publish_id]

    def list_published(self) -> tuple[PublishedContent, ...]:
        """Return published snapshots only. Working drafts are never included."""
        return tuple(self._published.values())
