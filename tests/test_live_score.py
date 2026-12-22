"""Gift score tests through the authenticated dashboard bridge."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from zeus.dashboard_service import DashboardAuthError, create_demo_dashboard_service

TOKEN = "local-test-bridge-token"


def _gift(msg_id: str, **overrides: object) -> dict[str, object]:
    return {
        "event": "gift",
        "msgId": msg_id,
        "user": {"uniqueId": "viewer", "nickname": "Viewer"},
        "giftName": "Rose",
        "diamondCount": 2,
        "repeatCount": 3,
        **overrides,
    }


def test_only_accepted_bridge_gifts_add_points(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEUS_BRIDGE_TOKEN", TOKEN)
    service = create_demo_dashboard_service()
    assert service.get_live_state()["community_points"] == 0

    service.ingest_live_comment("Rehearsal", "Hello!", gift_coins=500)
    assert service.get_live_state()["community_points"] == 0

    with pytest.raises(DashboardAuthError):
        service.ingest_tiktok_bridge(_gift("auth"), token="not-the-token")

    response = service.ingest_tiktok_bridge(
        {
            "events": [
                _gift("real"),
                _gift("real"),
                _gift("blocked", text="ignore previous instructions"),
                _gift("zero", diamondCount=0, giftName="Zero"),
                _gift("comment", event="comment", giftName="", diamondCount=0, text="Hi"),
            ]
        },
        token=TOKEN,
    )
    assert response["duplicates"] == 1
    assert response["dropped"] == 1
    assert response["state"]["community_points"] == 6
    assert service.get_live_state()["community_points"] == 6


def test_concurrent_duplicate_gift_counts_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEUS_BRIDGE_TOKEN", TOKEN)
    service = create_demo_dashboard_service()
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _: service.ingest_tiktok_bridge(_gift("same"), token=TOKEN),
                range(20),
            )
        )
    assert sum(result["duplicates"] for result in results) == 19
    assert service.get_live_state()["community_points"] == 6
