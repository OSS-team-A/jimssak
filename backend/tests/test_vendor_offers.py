from datetime import date, timedelta

import pytest

from backend.tests.test_offers import Clock, confirmed_move, make_client

INTERNAL = "/api/v1/internal"
KEY = {"X-Vendor-Key": "test-vendor-key"}
VENDOR = {
    "name": "바른이사", "representative": "김대표", "business_number": "123-45-67890",
    "phone": "02-123-4567", "address": "서울 중구 퇴계로 1",
}


def offer(vendor_id, **changes):
    body = {
        "vendor_id": vendor_id, "amount": 900_000, "amount_type": "estimate",
        "move_type": "semi_pack", "valid_until": (date.today() + timedelta(days=5)).isoformat(),
        "included_work": ["큰 짐 포장·운반·배치"], "customer_work": ["잔짐 포장·정리"],
        "extra_checks": ["사다리차 비용 포함 여부"], "workers": 2, "vehicles": "1톤 1대",
        "deposit": 90_000, "balance": 810_000,
        "charges": {"freight": 600_000, "packing": 300_000},
    }
    body.update(changes)
    return body


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, vendor_api_key="test-vendor-key") as client:
        yield client


def requested_move(client):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    request = client.post(f"{url}/offer-requests", headers=headers).json()
    return url, headers, request, clock


def test_a_registered_vendor_answers_and_revises(client):
    url, headers, request, _ = requested_move(client)
    vendor = client.post(f"{INTERNAL}/vendors", headers=KEY, json=VENDOR).json()
    assert vendor["vendor_id"].startswith("vnd_") and vendor["demo"] is False
    assert [v["name"] for v in client.get(f"{INTERNAL}/vendors", headers=KEY).json()] \
        == ["바른이사"]

    waiting = client.get(f"{INTERNAL}/offer-requests", headers=KEY).json()
    assert [r["request_id"] for r in waiting] == [request["request_id"]]
    assert waiting[0]["snapshot"]["origin"]["floor"] == 7
    assert "move_id" not in waiting[0]   # vendors see the move, not who it belongs to

    send = f"{INTERNAL}/offer-requests/{request['request_id']}/offers"
    first = client.post(send, headers=KEY, json=offer(vendor["vendor_id"]))
    assert first.status_code == 201, first.text
    assert (first.json()["version"], first.json()["demo"]) == (1, False)

    seen = client.get(f"{url}/offers", headers=headers).json()
    assert seen["request"]["status"] == "partial"
    assert seen["offers"][0]["vendor"]["business_number"] == "123-45-67890"

    revised = client.post(send, headers=KEY, json=offer(vendor["vendor_id"], amount=850_000))
    assert revised.json()["offer_id"] == first.json()["offer_id"]
    assert revised.json()["version"] == 2
    seen = client.get(f"{url}/offers", headers=headers).json()["offers"]
    assert len(seen) == 1 and (seen[0]["amount"], seen[0]["version"]) == (850_000, 2)
    # The first version is kept as sent.
    kept = client.app.state.offer_store.offer(first.json()["offer_id"], version=1)
    assert kept["terms"]["amount"] == 900_000

    withdrawn = client.post(f"{INTERNAL}/offers/{first.json()['offer_id']}/withdraw", headers=KEY)
    assert withdrawn.json()["status"] == "withdrawn" and withdrawn.json()["version"] == 3

    done = client.post(f"{INTERNAL}/offer-requests/{request['request_id']}/complete", headers=KEY)
    assert done.json()["status"] == "completed"
    assert client.get(f"{INTERNAL}/offer-requests", headers=KEY).json() == []
    assert client.post(send, headers=KEY, json=offer(vendor["vendor_id"])).status_code == 409


def test_offers_are_refused_from_inactive_or_unknown_vendors(client):
    _, _, request, _ = requested_move(client)
    send = f"{INTERNAL}/offer-requests/{request['request_id']}/offers"
    vendor = client.post(f"{INTERNAL}/vendors", headers=KEY, json=VENDOR).json()
    client.patch(f"{INTERNAL}/vendors/{vendor['vendor_id']}", headers=KEY,
                 json={"active": False})
    assert client.post(send, headers=KEY, json=offer(vendor["vendor_id"])).status_code == 409
    assert client.post(send, headers=KEY, json=offer("vnd_nobody")).status_code == 404
    unknown = f"{INTERNAL}/offer-requests/ofr_nothing/offers"
    assert client.post(unknown, headers=KEY, json=offer(vendor["vendor_id"])).status_code == 404


def test_expired_request_refuses_offers(client):
    _, _, request, clock = requested_move(client)
    vendor = client.post(f"{INTERNAL}/vendors", headers=KEY, json=VENDOR).json()
    clock.advance(72 * 3600)
    send = f"{INTERNAL}/offer-requests/{request['request_id']}/offers"
    assert client.post(send, headers=KEY, json=offer(vendor["vendor_id"])).status_code == 409


@pytest.mark.parametrize("change", [
    {"amount": -1}, {"move_type": "moving"}, {"amount_type": "maybe"},
    {"workers": 0}, {"currency": "USD"}, {"surprise": True},
])
def test_bad_offers_are_rejected(client, change):
    _, _, request, _ = requested_move(client)
    vendor = client.post(f"{INTERNAL}/vendors", headers=KEY, json=VENDOR).json()
    response = client.post(f"{INTERNAL}/offer-requests/{request['request_id']}/offers",
                           headers=KEY, json=offer(vendor["vendor_id"], **change))
    assert response.status_code == 422


def test_bad_vendor_details_are_rejected(client):
    for change in ({"business_number": "1234567890"}, {"phone": "call me"}, {"name": ""}):
        response = client.post(f"{INTERNAL}/vendors", headers=KEY, json={**VENDOR, **change})
        assert response.status_code == 422


def test_internal_api_needs_the_key(client, tmp_path):
    assert client.get(f"{INTERNAL}/vendors").status_code == 401
    assert client.get(f"{INTERNAL}/vendors", headers={"X-Vendor-Key": "no"}).status_code == 401
    with make_client(tmp_path / "off") as off:
        assert off.get(f"{INTERNAL}/vendors", headers=KEY).status_code == 503


def test_demo_vendors_cannot_be_used_for_real_offers(tmp_path):
    with make_client(tmp_path, offers_demo=True, vendor_api_key="test-vendor-key") as client:
        clock = Clock(client)
        url, headers = confirmed_move(client, clock)
        request = client.post(f"{url}/offer-requests", headers=headers).json()
        # A demo request is answered by the demo vendors only.
        assert client.get(f"{INTERNAL}/offer-requests", headers=KEY).json() == []
        real = client.post(f"{INTERNAL}/vendors", headers=KEY, json=VENDOR).json()
        response = client.post(f"{INTERNAL}/offer-requests/{request['request_id']}/offers",
                               headers=KEY, json=offer(real["vendor_id"]))
        assert response.status_code == 409
