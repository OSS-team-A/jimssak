from datetime import date, timedelta

import pytest

from backend.app.api import offers as offers_api
from backend.tests.test_offers import Clock, confirmed_move, make_client
from backend.tests.test_vendor_offers import INTERNAL, KEY, VENDOR, offer


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, offers_demo=True, vendor_api_key="test-vendor-key") as client:
        yield client


def demo_offers(client):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    client.post(f"{url}/offer-requests", headers=headers)
    clock.advance(4)
    return url, headers, client.get(f"{url}/offers", headers=headers).json()["offers"], clock


def test_contract_draft_from_a_picked_offer(client):
    url, headers, offers, _ = demo_offers(client)
    picked = offers[0]
    created = client.post(f"{url}/contract-drafts", headers=headers,
                          json={"offer_id": picked["offer_id"]})
    assert created.status_code == 201, created.text
    draft = created.json()
    assert draft["draft_id"].startswith("cdr_") and draft["version"] == 1
    assert (draft["offer_id"], draft["offer_version"]) == (picked["offer_id"], 1)
    assert draft["status"] == "draft" and draft["demo"] is True
    assert draft["charges"]["total"] == picked["amount"]
    assert draft["deposit"] + draft["balance"] == picked["amount"]
    assert draft["vendor"]["name"] == "A업체"
    assert draft["move"]["origin"] == "서울 중구 퇴계로36길 2"
    assert [item["label_ko"] for item in draft["items"]] == ["책상", "의자"]
    assert draft["work"]["move_type"] == "semi_pack"
    # Nothing is guessed: the demo vendor's legal details and the customer are missing.
    for field in ("customer.name", "customer.phone", "vendor.business_number",
                  "vendor.representative", "move.pickup_date"):
        assert field in draft["missing_fields"]

    revised = client.patch(f"{url}/contract-drafts/{draft['draft_id']}", headers=headers,
                           json={"customer_name": "홍길동", "customer_phone": "010-1234-5678",
                                 "special_terms": "엘리베이터 사용 예약 필요"})
    assert revised.status_code == 200, revised.text
    assert revised.json()["version"] == 2
    assert revised.json()["customer"]["name"] == "홍길동"
    assert "customer.name" not in revised.json()["missing_fields"]
    assert revised.json()["special_terms"] == "엘리베이터 사용 예약 필요"

    path = f"{url}/contract-drafts/{draft['draft_id']}"
    assert client.get(path, headers=headers).json()["version"] == 2
    first = client.get(f"{path}?version=1", headers=headers).json()
    assert first["customer"]["name"] is None   # the first version is kept as it was
    assert client.get(f"{path}?version=9", headers=headers).status_code == 404


def test_stale_offer_needs_confirmation(client):
    url, headers, offers, _ = demo_offers(client)
    client.patch(url, headers=headers, json={
        "origin": {"road_address": "서울 중구 퇴계로36길 4", "floor": 1},
    })
    body = {"offer_id": offers[0]["offer_id"]}
    refused = client.post(f"{url}/contract-drafts", headers=headers, json=body)
    assert refused.status_code == 409
    confirmed = client.post(f"{url}/contract-drafts", headers=headers,
                            json={**body, "confirm_stale": True}).json()
    assert confirmed["based_on_stale_offer"] is True
    # Built on what the vendor quoted for, not on the changed address.
    assert confirmed["move"]["origin"] == "서울 중구 퇴계로36길 2"


def test_withdrawn_or_expired_offers_cannot_be_used(client, monkeypatch):
    clock = Clock(client)
    url, headers = confirmed_move(client, clock)
    # A request answered by a real vendor: the demo mode is on only for the store's own
    # requests, so this one is made with it switched off.
    client.app.state.offers_demo = False
    request = client.post(f"{url}/offer-requests", headers=headers).json()
    vendor = client.post(f"{INTERNAL}/vendors", headers=KEY, json=VENDOR).json()
    sent = client.post(f"{INTERNAL}/offer-requests/{request['request_id']}/offers",
                       headers=KEY, json=offer(vendor["vendor_id"])).json()
    body = {"offer_id": sent["offer_id"]}

    draft = client.post(f"{url}/contract-drafts", headers=headers, json=body).json()
    assert draft["demo"] is False and draft["vendor"]["business_number"] == "123-45-67890"
    assert "vendor.business_number" not in draft["missing_fields"]

    monkeypatch.setattr(offers_api, "today_kst", lambda: date.today() + timedelta(days=30))
    assert client.post(f"{url}/contract-drafts", headers=headers, json=body).status_code == 409
    monkeypatch.undo()
    client.post(f"{INTERNAL}/offers/{sent['offer_id']}/withdraw", headers=KEY)
    assert client.post(f"{url}/contract-drafts", headers=headers, json=body).status_code == 409


def test_contract_drafts_are_private(client):
    url, headers, offers, clock = demo_offers(client)
    draft = client.post(f"{url}/contract-drafts", headers=headers,
                        json={"offer_id": offers[0]["offer_id"]}).json()
    other_url, other = confirmed_move(client, clock)
    assert client.get(f"{url}/contract-drafts/{draft['draft_id']}",
                      headers=other).status_code == 404
    # Another move's offer cannot be used from one's own move.
    stolen = client.post(f"{other_url}/contract-drafts", headers=other,
                         json={"offer_id": offers[0]["offer_id"]})
    assert stolen.status_code == 404
    assert client.get(f"{other_url}/contract-drafts/{draft['draft_id']}",
                      headers=other).status_code == 404


@pytest.mark.parametrize("change", [
    {"customer_phone": "call me"}, {"customer_name": ""}, {"surprise": 1},
])
def test_bad_contract_input_is_rejected(client, change):
    url, headers, offers, _ = demo_offers(client)
    response = client.post(f"{url}/contract-drafts", headers=headers,
                           json={"offer_id": offers[0]["offer_id"], **change})
    assert response.status_code == 422
