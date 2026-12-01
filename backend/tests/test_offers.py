import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app

MOVES = "/api/v1/moves"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 1000


class Clock:
    def __init__(self, client):
        self.now = 1_800_000_000.0
        for store in ("analysis_store", "comparison_store", "offer_store"):
            getattr(client.app.state, store).clock = lambda: self.now

    def advance(self, seconds):
        self.now += seconds


def make_client(tmp_path, **overrides):
    values = {"media_dir": tmp_path / "media", "analysis_demo": True,
              "analysis_demo_seconds": 6, "offers_demo_seconds": 4, **overrides}
    return TestClient(create_app(Settings(**values)))


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, offers_demo=True) as client:
        yield client


def confirmed_move(client, clock):
    body = client.post(MOVES).json()
    url, headers = f"{MOVES}/{body['move_id']}", {"X-Guest-Token": body["guest_token"]}
    client.post(f"{url}/media", headers=headers, files={"file": ("room.mp4", MP4, "video/mp4")})
    clock.advance(6)
    client.patch(url, headers=headers, json={
        "origin": {"road_address": "서울 중구 퇴계로36길 2", "floor": 7},
        "destination": {"road_address": "서울 성동구 월계로44가길 8", "floor": 2,
                        "elevator": "available"},
    })
    assert client.post(f"{url}/inventory/confirm", headers=headers).status_code == 204
    return url, headers


def test_demo_vendors_answer_an_offer_request(client):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    assert client.get(f"{url}/offers", headers=headers).json() == {"request": None, "offers": []}

    created = client.post(f"{url}/offer-requests", headers=headers)
    assert created.status_code == 201, created.text
    request = created.json()
    assert request["status"] == "pending" and request["offers"] == [] and request["demo"]
    assert request["request_id"].startswith("ofr_") and request["inventory_version"]

    clock.advance(4)
    again = client.get(f"{url}/offer-requests/{request['request_id']}", headers=headers).json()
    assert again["status"] == "completed"
    names = [offer["vendor"]["name"] for offer in again["offers"]]
    assert names == ["A업체", "B업체", "C업체"]
    first = again["offers"][0]
    assert first["demo"] and first["vendor"]["demo"] and not first["stale"]
    assert first["amount_type"] == "estimate" and first["currency"] == "KRW"
    assert first["move_type"] == "semi_pack" and first["status"] == "submitted"
    assert first["included_work"] and first["customer_work"]
    # The 7th-floor origin has no known elevator: a ladder truck is assumed, so vendors flag it.
    assert "사다리차 비용 포함 여부" in first["extra_checks"]
    # Demo vendors have no legal details: nothing is made up.
    assert first["vendor"]["business_number"] is None

    cards = client.get(f"{url}/offers", headers=headers).json()
    assert cards["request"]["request_id"] == request["request_id"]
    assert [o["offer_id"] for o in cards["offers"]] == [o["offer_id"] for o in again["offers"]]


def test_retried_request_is_not_duplicated(client):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    keyed = {**headers, "Idempotency-Key": "tap-1"}
    first = client.post(f"{url}/offer-requests", headers=keyed)
    retry = client.post(f"{url}/offer-requests", headers=keyed)
    assert (first.status_code, retry.status_code) == (201, 200)
    assert first.json()["request_id"] == retry.json()["request_id"]
    other = client.post(f"{url}/offer-requests", headers={**headers, "Idempotency-Key": "tap-2"})
    assert other.status_code == 201 and other.json()["request_id"] != first.json()["request_id"]


def test_request_needs_a_confirmed_list(client):
    clock = Clock(client)
    body = client.post(MOVES).json()
    url, headers = f"{MOVES}/{body['move_id']}", {"X-Guest-Token": body["guest_token"]}
    assert client.post(f"{url}/offer-requests", headers=headers).status_code == 409
    client.post(f"{url}/media", headers=headers, files={"file": ("room.mp4", MP4, "video/mp4")})
    clock.advance(6)
    assert client.post(f"{url}/offer-requests", headers=headers).status_code == 409


def test_offers_go_stale_when_the_list_or_conditions_change(client):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    request = client.post(f"{url}/offer-requests", headers=headers).json()
    clock.advance(4)
    assert not client.get(f"{url}/offers", headers=headers).json()["offers"][0]["stale"]

    # A changed floor is a changed condition.
    client.patch(url, headers=headers, json={
        "origin": {"road_address": "서울 중구 퇴계로36길 2", "floor": 3},
    })
    cards = client.get(f"{url}/offers", headers=headers).json()
    assert all(offer["stale"] for offer in cards["offers"])
    assert cards["request"]["inventory_version"] == request["inventory_version"]


def test_without_vendors_the_request_waits_then_expires(tmp_path):
    with make_client(tmp_path, offer_request_hours=1) as client:
        clock = Clock(client)
        url, headers = confirmed_move(client, clock)
        request = client.post(f"{url}/offer-requests", headers=headers).json()
        assert request["demo"] is False
        clock.advance(600)
        waiting = client.get(f"{url}/offer-requests/{request['request_id']}", headers=headers)
        assert waiting.json()["status"] == "pending" and waiting.json()["offers"] == []
        clock.advance(3600)
        expired = client.get(f"{url}/offer-requests/{request['request_id']}",
                             headers=headers).json()
        assert expired["status"] == "expired" and expired["error"]


def test_offer_requests_are_private(client):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    request = client.post(f"{url}/offer-requests", headers=headers).json()
    other_url, other = confirmed_move(client, clock)
    path = f"offer-requests/{request['request_id']}"
    assert client.get(f"{url}/{path}", headers=other).status_code == 404
    # Another move's request is not reachable through one's own move either.
    assert client.get(f"{other_url}/{path}", headers=other).status_code == 404
    assert client.get(f"{url}/offers").status_code == 401
