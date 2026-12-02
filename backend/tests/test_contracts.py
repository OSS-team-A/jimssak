from datetime import date, timedelta

import pytest

from backend.app.api import offers as offers_api
from backend.app.services.contracts import with_ro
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


def test_drafts_are_listed_and_one_is_finalized(client):
    url, headers, offers, _ = demo_offers(client)
    store = client.app.state.contract_store
    store.clock = lambda: 1_000
    a = client.post(f"{url}/contract-drafts", headers=headers,
                    json={"offer_id": offers[0]["offer_id"]}).json()
    client.patch(f"{url}/contract-drafts/{a['draft_id']}", headers=headers,
                 json={"customer_name": "홍길동"})
    store.clock = lambda: 2_000
    b = client.post(f"{url}/contract-drafts", headers=headers,
                    json={"offer_id": offers[1]["offer_id"]}).json()

    listed = client.get(f"{url}/contract-drafts", headers=headers)
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert body["final_draft_id"] is None
    # One row per draft, its latest version, newest first.
    assert [(d["draft_id"], d["version"]) for d in body["drafts"]] \
        == [(b["draft_id"], 1), (a["draft_id"], 2)]
    assert body["drafts"][1] | {"created_at": None} == {
        "draft_id": a["draft_id"], "version": 2, "status": "draft",
        "offer_id": offers[0]["offer_id"], "vendor_name": "A업체",
        "total": offers[0]["amount"], "created_at": None,
    }

    path = f"{url}/contract-drafts/{a['draft_id']}/finalize"
    final = client.post(path, headers=headers)
    assert final.status_code == 200, final.text
    assert final.json()["status"] == "signed" and final.json()["version"] == 3
    assert final.json()["customer"]["name"] == "홍길동"
    # Pressing it again is safe and gives the same draft.
    assert client.post(path, headers=headers).json() == final.json()

    body = client.get(f"{url}/contract-drafts", headers=headers).json()
    assert body["final_draft_id"] == a["draft_id"]
    shown = {d["draft_id"]: (d["version"], d["status"]) for d in body["drafts"]}
    assert shown == {a["draft_id"]: (3, "signed"), b["draft_id"]: (1, "draft")}


def test_after_finalizing_the_drafts_are_fixed(client):
    url, headers, offers, _ = demo_offers(client)
    a, b = (client.post(f"{url}/contract-drafts", headers=headers,
                        json={"offer_id": offer["offer_id"]}).json() for offer in offers[:2])
    client.post(f"{url}/contract-drafts/{a['draft_id']}/finalize", headers=headers)

    for response in (
        client.post(f"{url}/contract-drafts/{b['draft_id']}/finalize", headers=headers),
        client.post(f"{url}/contract-drafts", headers=headers,
                    json={"offer_id": offers[1]["offer_id"]}),
        client.patch(f"{url}/contract-drafts/{a['draft_id']}", headers=headers,
                     json={"special_terms": "추가"}),
    ):
        assert response.status_code == 409
        assert response.json()["detail"] == "이미 A업체로 확정했어요."
    assert client.get(f"{url}/contract-drafts", headers=headers).json()["final_draft_id"] \
        == a["draft_id"]


def test_finalizing_needs_access_to_the_move(client):
    url, headers, offers, clock = demo_offers(client)
    draft = client.post(f"{url}/contract-drafts", headers=headers,
                        json={"offer_id": offers[0]["offer_id"]}).json()
    path = f"{url}/contract-drafts/{draft['draft_id']}/finalize"
    other_url, other = confirmed_move(client, clock)
    assert client.post(path, headers=other).status_code == 404
    assert client.get(f"{url}/contract-drafts", headers=other).status_code == 404
    assert client.post(path).status_code == 401
    assert client.get(f"{url}/contract-drafts").status_code == 401
    # Another move's draft cannot be finalized from one's own move.
    assert client.post(f"{other_url}/contract-drafts/{draft['draft_id']}/finalize",
                       headers=other).status_code == 404
    assert client.post(f"{url}/contract-drafts/cdr_nothing/finalize",
                       headers=headers).status_code == 404
    assert client.get(f"{other_url}/contract-drafts", headers=other).json() \
        == {"drafts": [], "final_draft_id": None}


@pytest.mark.parametrize(("name", "expected"), [
    ("A업체", "A업체로"), ("바른이사", "바른이사로"), ("한결", "한결로"),
    ("이삿짐센터", "이삿짐센터로"), ("짐싹이사집", "짐싹이사집으로"), ("ABC", "ABC로"),
])
def test_vendor_name_particle(name, expected):
    assert with_ro(name) == expected
