import copy
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas.move_chat import ChatInterpretation
from backend.app.schemas.moves import KST

MOVES = "/api/v1/moves"
WORKER = "/api/v1/internal/analyses"
KEY = {"X-Worker-Key": "test-worker-key"}
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 1000


def make_client(tmp_path, **overrides):
    values = {
        "media_dir": tmp_path / "media",
        "analysis_worker_key": "test-worker-key", "analysis_timeout_seconds": 600,
        "analysis_demo_seconds": 6, **overrides,
    }
    settings = Settings(**values)
    return TestClient(create_app(settings))


class Clock:
    def __init__(self, client):
        self.now = 1_800_000_000.0
        client.app.state.analysis_store.clock = lambda: self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as client:
        yield client


@pytest.fixture
def demo_client(tmp_path):
    with make_client(tmp_path, analysis_demo=True) as client:
        yield client


def new_move(client):
    body = client.post(MOVES).json()
    return f"{MOVES}/{body['move_id']}", {"X-Guest-Token": body["guest_token"]}


def upload(client, url, headers, name="room.mp4"):
    response = client.post(f"{url}/media", headers=headers,
                           files={"file": (name, MP4, "video/mp4")})
    assert response.status_code == 201
    return response.json()


def analysis(client, url, headers):
    return client.get(url, headers=headers).json()["data"]["analysis"]


# --- status without an analyzer ---

def test_no_video_means_not_started(client):
    url, headers = new_move(client)
    assert analysis(client, url, headers)["status"] == "not_started"


def test_upload_queues_an_analysis_that_waits_for_the_analyzer(client):
    clock = Clock(client)
    url, headers = new_move(client)
    upload(client, url, headers)
    queued = analysis(client, url, headers)
    assert queued["status"] == "queued" and queued["analysis_id"].startswith("an_")
    assert queued["demo"] is False
    clock.advance(60)
    assert analysis(client, url, headers)["status"] == "queued"
    result = client.get(f"{url}/analysis", headers=headers).json()
    assert result["status"] == "queued" and result["items"] == []


def test_stuck_job_times_out(client):
    clock = Clock(client)
    url, headers = new_move(client)
    upload(client, url, headers)
    clock.advance(600)
    failed = analysis(client, url, headers)
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "timeout" and failed["error"]["retryable"] is True
    assert client.post(f"{WORKER}/claim", headers=KEY).status_code == 204


# --- demo analyzer ---

def test_demo_analyzer_finishes_with_sample_items(demo_client):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    assert analysis(demo_client, url, headers)["status"] == "queued"
    clock.advance(3)
    running = analysis(demo_client, url, headers)
    assert running["status"] == "running" and 0 < running["progress"] < 1
    clock.advance(3)
    done = analysis(demo_client, url, headers)
    assert done["status"] == "completed" and done["demo"] is True and done["item_count"] == 2

    # The agreed v2.0 example, with this job's IDs: a desk and a chair.
    result = demo_client.get(f"{url}/analysis", headers=headers).json()
    assert list(result) == ["schema_version", "analysis_id", "status", "progress", "video",
                            "items", "warnings", "error", "demo"]
    assert result["schema_version"] == "2.0" and result["analysis_id"] == done["analysis_id"]
    assert result["video"]["duration_s"] == 42.5
    desk, chair = result["items"]
    assert (desk["label"], desk["label_ko"], chair["label"], chair["label_ko"]) == (
        "desk", "책상", "chair", "의자")
    assert {desk["source"], chair["source"]} == {"demo"}
    assert chair["needs_review"] and chair["dimensions_cm"]["depth"] is None
    assert [s["time_ms"] for s in desk["snapshots"]] == [4200]
    assert desk["snapshots"][0]["image_url"].endswith("/desk.jpg")
    assert chair["snapshots"][0]["image_url"].endswith("/chair.jpg")

    photo = demo_client.get(chair["snapshots"][0]["image_url"], headers=headers)
    assert photo.status_code == 200 and photo.headers["content-type"] == "image/jpeg"
    assert photo.content[:2] == b"\xff\xd8"  # a JPEG


def test_analysis_result_has_the_same_shape_before_completion(client):
    url, headers = new_move(client)
    assert client.get(f"{url}/analysis", headers=headers).json()["status"] == "not_started"
    media = upload(client, url, headers)
    queued = client.get(f"{url}/analysis", headers=headers).json()
    assert queued["schema_version"] == "2.0" and queued["status"] == "queued"
    assert queued["video"]["video_id"] == media["media_id"] and queued["items"] == []


def test_demo_inventory_edits_and_confirmation(demo_client):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    inventory = f"{url}/inventory"
    _, other = new_move(demo_client)
    assert demo_client.get(inventory, headers=other).status_code == 404
    upload(demo_client, url, headers)
    assert demo_client.get(inventory, headers=headers).json()["status"] == "empty"
    clock.advance(6)
    original = demo_client.get(f"{url}/analysis", headers=headers).json()["items"]
    chair = original[1]
    listed = demo_client.get(inventory, headers=headers).json()["items"][1]
    for field in ("needs_review", "review_reasons", "dimensions_status", "confidence"):
        assert listed[field] == chair[field]
    item_url = f"{inventory}/items/{chair['item_id']}"
    update = {"quantity": 2, "dimensions_cm": {"depth": 48}, "notes": "포장",
              "disassembly_required": True}
    edited = demo_client.patch(item_url, headers=headers, json=update).json()
    assert edited["needs_review"] and edited["review_reasons"] == chair["review_reasons"]
    assert edited["dimensions_cm"] == {**chair["dimensions_cm"], "depth": 48}
    assert edited["notes"] == "포장" and edited["disassembly_required"]
    assert demo_client.patch(item_url, headers=headers, json={"quantity": 0}).status_code == 422

    extra = demo_client.post(f"{inventory}/items", headers=headers, json={"label_ko": "박스"})
    assert extra.status_code == 201 and extra.json()["source"] == "user"
    added_url = f"{inventory}/items/{extra.json()['item_id']}"
    assert demo_client.delete(added_url, headers=headers).status_code == 204
    summary = demo_client.get(url, headers=headers).json()["data"]["inventory"]
    assert summary == {"status": "draft", "item_count": 2, "total_quantity": 3}
    assert demo_client.post(f"{inventory}/confirm", headers=headers).status_code == 204
    confirmed = demo_client.get(inventory, headers=headers).json()
    assert confirmed["status"] == "confirmed" and confirmed["items"][1]["quantity"] == 2
    assert demo_client.delete(item_url, headers=headers).status_code == 409
    assert demo_client.delete(f"{inventory}/confirm", headers=headers).status_code == 204
    assert demo_client.get(inventory, headers=headers).json()["status"] == "draft"
    for length, expected in ((501, 422), (500, 200)):
        response = demo_client.patch(item_url, headers=headers, json={"notes": "x" * length})
        assert response.status_code == expected
    assert demo_client.post(f"{inventory}/confirm", headers=headers).status_code == 204
    assert demo_client.get(f"{url}/analysis", headers=headers).json()["items"] == original

    upload(demo_client, url, headers, name="retake.mp4")
    assert demo_client.get(inventory, headers=headers).json()["items"] == []
    clock.advance(6)
    fresh = demo_client.get(inventory, headers=headers).json()
    assert fresh["status"] == "draft" and fresh["items"][1]["quantity"] == 1


def test_chat_applies_inventory_and_move_changes_only_after_confirmation(demo_client, monkeypatch):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    _, other = new_move(demo_client)
    upload(demo_client, url, headers)
    clock.advance(6)
    inventory_url = f"{url}/inventory"
    chair = demo_client.get(inventory_url, headers=headers).json()["items"][1]
    pickup = datetime.now(KST).date() + timedelta(days=2)
    delivery = pickup + timedelta(days=2)
    proposal = ChatInterpretation.model_validate({
        "message": "의자 수량과 이사 일정을 바꿀까요?",
        "changes": {
            "items": [
                {"action": "update", "item_id": chair["item_id"], "changes": {"quantity": 3}},
                {"action": "add", "item": {"label_ko": "모니터 27인치"}},
            ],
            "move_date": pickup.isoformat(), "start_time": "09:00",
            "review": {"delivery_date": delivery.isoformat(), "notes": "트럭 진입 제한"},
        },
        "follow_up": "의자는 분리해서 옮길 수 있나요?",
        "choices": ["분리할 수 있어요", "잘 모르겠어요"],
    })
    monkeypatch.setattr(demo_client.app.state.move_chat, "interpret", lambda *_: proposal)
    response = demo_client.post(f"{url}/chat", headers=headers, json={"message": "목록 수정"})
    assert response.status_code == 200
    preview = response.json()
    assert any("1개 → 3개" in line for line in preview["summary"])
    assert demo_client.get(inventory_url, headers=headers).json()["items"][1]["quantity"] == 1
    assert demo_client.get(url, headers=headers).json()["data"]["review"] is None

    body = {"proposal_id": preview["proposal_id"]}
    assert demo_client.post(f"{url}/chat/apply", headers=other, json=body).status_code == 404
    first = demo_client.post(f"{url}/chat/apply", headers=headers, json=body)
    assert first.status_code == 200
    applied = first.json()
    assert applied["inventory"]["items"][1]["quantity"] == 3
    assert applied["inventory"]["items"][2]["label_ko"] == "모니터 27인치"
    assert applied["choices"] == ["분리할 수 있어요", "잘 모르겠어요"]
    assert applied["advance"] is False
    replay = demo_client.post(f"{url}/chat/apply", headers=headers, json=body)
    assert replay.json() == applied
    move = demo_client.get(url, headers=headers).json()["data"]
    assert move["schedule"]["value"]["move_date"] == pickup.isoformat()
    assert move["review"] == {"delivery_date": delivery.isoformat(), "notes": "트럭 진입 제한"}


def test_chat_changes_the_ladder_choice(demo_client, monkeypatch):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    clock.advance(6)
    place = {"road_address": "서울 중구 퇴계로36길 2", "detail_address": "701호", "floor": 7}
    demo_client.patch(url, headers=headers, json={"destination": place})
    before = demo_client.get(url, headers=headers).json()["data"]["destination"]["value"]
    assert (before["ladder"], before["ladder_source"]) == ("use", "default")

    proposal = ChatInterpretation.model_validate({
        "message": "도착지에서 사다리차를 쓰지 않는 것으로 바꿀까요?",
        "changes": {"destination": {"ladder": "not_use"}},
    })
    monkeypatch.setattr(demo_client.app.state.move_chat, "interpret", lambda *_: proposal)
    reply = demo_client.post(f"{url}/chat", headers=headers, json={"message": "사다리차 못 써요"})
    assert reply.json()["summary"] == ["도착지 사다리차 → 사용 안 함"]
    applied = demo_client.post(f"{url}/chat/apply", headers=headers,
                               json={"proposal_id": reply.json()["proposal_id"]})
    assert applied.status_code == 200, applied.text
    after = demo_client.get(url, headers=headers).json()["data"]["destination"]["value"]
    assert (after["ladder"], after["ladder_source"]) == ("not_use", "user")
    assert (after["floor"], after["detail_address"]) == (7, "701호")


def test_chat_asks_for_missing_size_then_adds_item_without_confirmation(demo_client, monkeypatch):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    clock.advance(6)
    inventory_url = f"{url}/inventory"
    before = demo_client.get(inventory_url, headers=headers).json()
    responses = iter([
        ChatInterpretation.model_validate({
            "message": "스피커를 추가할까요?",
            "changes": {"items": [{"action": "add", "item": {"label_ko": "스피커"}}]},
        }),
        ChatInterpretation.model_validate({
            "message": "스피커를 추가할까요?",
            "changes": {"items": [{"action": "add", "item": {
                "label_ko": "스피커", "notes": "크기: 220x140mm (측정 방향 미확인)",
            }}]},
        }),
    ])
    monkeypatch.setattr(demo_client.app.state.move_chat, "interpret", lambda *_: next(responses))
    first = demo_client.post(f"{url}/chat", headers=headers, json={"message": "스피커 추가해줘"})
    assert first.status_code == 200
    assert first.json()["proposal_id"] is None
    assert "크기" in first.json()["message"]
    assert first.json()["inventory"] is None
    assert demo_client.get(inventory_url, headers=headers).json() == before

    second = demo_client.post(f"{url}/chat", headers=headers, json={
        "message": "220x140mm야",
        "history": [
            {"role": "user", "content": "스피커 추가해줘"},
            {"role": "assistant", "content": first.json()["message"]},
        ],
    })
    assert second.status_code == 200
    assert second.json()["proposal_id"] is None
    assert "이삿짐 목록에 추가했어요" in second.json()["message"]
    assert second.json()["inventory"]["total_quantity"] == before["total_quantity"] + 1
    assert second.json()["inventory"]["items"][-1]["label_ko"] == "스피커"
    assert second.json()["inventory"]["items"][-1]["notes"] == "크기: 220x140mm (측정 방향 미확인)"
    assert demo_client.get(inventory_url, headers=headers).json() == second.json()["inventory"]



def test_chat_question_offers_answers_the_server_understands(demo_client, monkeypatch):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    clock.advance(6)
    desk = demo_client.get(f"{url}/inventory", headers=headers).json()["items"][0]
    question = "책상을 이삿짐 목록에서 제외할까요, 그대로 둘까요?"
    replies = {
        "아 잠깐만 책상 다시 뺄까": {"message": question,
                                    "choices": ["제외할게요", "그대로 둘게요"]},
        "제외할게요": {"message": "책상을 제외할까요?", "changes": {"items": [
            {"action": "exclude", "item_id": desk["item_id"]}]},
            "choices": ["예", "아니요"]},
        # A reply that moves on has no buttons even if the model gave some.
        "그대로 둘게요": {"message": "그대로 둘게요.", "advance": True,
                       "choices": ["예", "아니요"]},
    }
    monkeypatch.setattr(demo_client.app.state.move_chat, "interpret",
                        lambda body, _: ChatInterpretation.model_validate(replies[body.message]))
    history = [{"role": "user", "content": "아 잠깐만 책상 다시 뺄까"},
               {"role": "assistant", "content": question}]

    asked = demo_client.post(f"{url}/chat", headers=headers,
                             json={"message": "아 잠깐만 책상 다시 뺄까"}).json()
    assert asked["choices"] == ["제외할게요", "그대로 둘게요"]
    assert (asked["proposal_id"], asked["advance"]) == (None, False)

    excluded = demo_client.post(f"{url}/chat", headers=headers,
                                json={"message": asked["choices"][0], "history": history}).json()
    assert excluded["summary"] == ["책상 1개 제외"] and excluded["choices"] == []

    kept = demo_client.post(f"{url}/chat", headers=headers,
                            json={"message": asked["choices"][1], "history": history}).json()
    assert (kept["choices"], kept["advance"], kept["proposal_id"]) == ([], True, None)


def test_size_question_offers_adding_without_a_size(demo_client, monkeypatch):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    clock.advance(6)
    before = demo_client.get(f"{url}/inventory", headers=headers).json()
    speaker = ChatInterpretation.model_validate({
        "message": "스피커를 추가할까요?",
        "changes": {"items": [{"action": "add", "item": {"label_ko": "스피커"}}]},
    })
    monkeypatch.setattr(demo_client.app.state.move_chat, "interpret", lambda *_: speaker)

    asked = demo_client.post(f"{url}/chat", headers=headers,
                             json={"message": "스피커 추가해줘"}).json()
    assert asked["choices"] == ["크기는 몰라요, 그냥 추가할게요", "추가하지 않을게요"]
    assert demo_client.get(f"{url}/inventory", headers=headers).json() == before

    added = demo_client.post(f"{url}/chat", headers=headers, json={
        "message": asked["choices"][0],
        "history": [{"role": "user", "content": "스피커 추가해줘"},
                    {"role": "assistant", "content": asked["message"]}],
    }).json()
    assert added["choices"] == [] and "추가했어요" in added["message"]
    item = added["inventory"]["items"][-1]
    assert item["label_ko"] == "스피커"
    assert item["dimensions_cm"] == {"width": None, "depth": None, "height": None}


@pytest.mark.parametrize(("given", "shown"), [
    (["1개", "2개", "3개"], ["1개", "2개", "3개"]),
    ([" 1개 ", "1개", "", "2개", "3개", "4개", "5개"], ["1개", "2개", "3개", "4개"]),
    (["네", "x" * 41], []),     # one usable answer is no choice
    ([], []),
])
def test_model_choices_are_tidied_not_rejected(given, shown):
    reply = ChatInterpretation.model_validate({"message": "몇 개 추가할까요?", "choices": given})
    assert reply.choices == shown


def test_chat_rejects_confirmation_after_inventory_changed(demo_client, monkeypatch):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    clock.advance(6)
    chair = demo_client.get(f"{url}/inventory", headers=headers).json()["items"][1]
    proposal = ChatInterpretation.model_validate({
        "message": "의자 3개로 바꿀까요?",
        "changes": {"items": [
            {"action": "update", "item_id": chair["item_id"], "changes": {"quantity": 3}},
        ]},
    })
    monkeypatch.setattr(demo_client.app.state.move_chat, "interpret", lambda *_: proposal)
    reply = demo_client.post(f"{url}/chat", headers=headers, json={"message": "의자 3개로"})
    assert reply.status_code == 200
    item_url = f"{url}/inventory/items/{chair['item_id']}"
    edit = demo_client.patch(item_url, headers=headers, json={"quantity": 2})
    assert edit.status_code == 200
    body = {"proposal_id": reply.json()["proposal_id"]}
    assert demo_client.post(f"{url}/chat/apply", headers=headers, json=body).status_code == 409
    assert demo_client.get(f"{url}/inventory", headers=headers).json()["items"][1]["quantity"] == 2


def test_demo_photos_are_private(demo_client):
    url, headers = new_move(demo_client)
    _, other = new_move(demo_client)
    assert demo_client.get(f"{url}/analysis/photos/chair.jpg", headers=other).status_code == 404
    assert demo_client.get(f"{url}/analysis/photos/chair.jpg").status_code == 401
    assert demo_client.get(f"{url}/analysis/photos/secret.jpg", headers=headers).status_code \
        == 404


def test_demo_failure_for_fail_files(demo_client):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers, name="fail-dark-room.mp4")
    clock.advance(6)
    failed = analysis(demo_client, url, headers)
    assert failed["status"] == "failed" and failed["error"]["retryable"] is True


def test_retake_starts_a_new_analysis(demo_client):
    clock = Clock(demo_client)
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers, name="fail-room.mp4")
    clock.advance(6)
    first = analysis(demo_client, url, headers)
    assert first["status"] == "failed"
    upload(demo_client, url, headers, name="retake.mp4")
    second = analysis(demo_client, url, headers)
    assert second["status"] == "queued" and second["analysis_id"] != first["analysis_id"]


def test_demo_jobs_are_not_handed_to_the_analyzer(demo_client):
    url, headers = new_move(demo_client)
    upload(demo_client, url, headers)
    assert demo_client.post(f"{WORKER}/claim", headers=KEY).status_code == 204


# --- the AI analyzer's internal API ---

def v2_result(job, **changes):
    result = {
        "schema_version": "2.0", "analysis_id": job["analysis_id"], "status": "completed",
        "progress": 1.0, "video": {"video_id": job["video_id"], "duration_s": 42.5},
        "items": [{
            "item_id": "item-1", "source": "ai", "label": "desk", "label_ko": "책상",
            "quantity": 1, "confidence": 0.91,
            "dimensions_cm": {"width": 120.3, "depth": 60.1, "height": 73.5},
            "dimensions_status": "estimated", "disassembly_required": None,
            "needs_review": False, "review_reasons": [], "snapshots": [],
        }],
        "warnings": [], "error": None,
    }
    result.update(changes)
    return result


def test_analyzer_takes_job_and_reports_result(client):
    url, headers = new_move(client)
    media = upload(client, url, headers)
    job = client.post(f"{WORKER}/claim", headers=KEY).json()
    assert job["video_id"] == media["media_id"] and job["content_type"] == "video/mp4"
    assert analysis(client, url, headers)["status"] == "running"

    video = client.get(job["video_url"], headers=KEY)
    assert video.status_code == 200 and video.content == MP4

    assert client.post(f"{WORKER}/{job['analysis_id']}/progress", headers=KEY,
                       json={"progress": 0.4}).json()["progress"] == 0.4
    assert analysis(client, url, headers)["progress"] == 0.4

    done = client.post(f"{WORKER}/{job['analysis_id']}/result", headers=KEY, json=v2_result(job))
    assert done.status_code == 200 and done.json()["status"] == "completed"
    result = client.get(f"{url}/analysis", headers=headers).json()
    assert result["demo"] is False and result["items"][0]["label_ko"] == "책상"
    # A finished job cannot be reported twice.
    assert client.post(f"{WORKER}/{job['analysis_id']}/result", headers=KEY,
                       json=v2_result(job)).status_code == 409


def test_analyzer_reports_failure(client):
    url, headers = new_move(client)
    upload(client, url, headers)
    job = client.post(f"{WORKER}/claim", headers=KEY).json()
    failure = v2_result(job, status="failed", items=[], error={
        "code": "video_too_dark", "message": "영상이 너무 어두워요", "retryable": True})
    assert client.post(f"{WORKER}/{job['analysis_id']}/result", headers=KEY,
                       json=failure).status_code == 200
    failed = analysis(client, url, headers)
    assert failed["status"] == "failed" and failed["error"]["code"] == "video_too_dark"


def test_late_result_for_replaced_video_is_refused(client):
    url, headers = new_move(client)
    upload(client, url, headers)
    old = client.post(f"{WORKER}/claim", headers=KEY).json()
    upload(client, url, headers, name="retake.mp4")
    late = client.post(f"{WORKER}/{old['analysis_id']}/result", headers=KEY, json=v2_result(old))
    assert late.status_code == 409
    assert analysis(client, url, headers)["status"] == "queued"


@pytest.mark.parametrize("change", [
    {"schema_version": "1.0"},
    {"analysis_id": "an_someone_else"},
    {"video": {"video_id": "room-01"}},
    {"status": "failed"},                         # failed without error
    {"items": [{"item_id": "x"}]},                # item missing fields
])
def test_bad_results_are_rejected(client, change):
    url, headers = new_move(client)
    upload(client, url, headers)
    job = client.post(f"{WORKER}/claim", headers=KEY).json()
    body = copy.deepcopy(v2_result(job))
    body.update(change)
    response = client.post(f"{WORKER}/{job['analysis_id']}/result", headers=KEY, json=body)
    assert response.status_code == 422
    assert analysis(client, url, headers)["status"] == "running"


def test_internal_api_needs_the_key(client, tmp_path):
    assert client.post(f"{WORKER}/claim").status_code == 401
    assert client.post(f"{WORKER}/claim", headers={"X-Worker-Key": "wrong"}).status_code == 401
    with make_client(tmp_path / "off", analysis_worker_key=None) as off:
        assert off.post(f"{WORKER}/claim", headers=KEY).status_code == 503
