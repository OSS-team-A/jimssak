from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status

from ..schemas.offers import Offer, OfferList, OfferRequestOut, OfferTerms, Vendor
from ..services.offers import OfferStore, move_snapshot, snapshot_version, today_kst
from .moves import AccessibleMove, AnalysisDep, GuardedRoute, MoveStoreDep

router = APIRouter(prefix="/api/v1/moves", tags=["vendor offers"], route_class=GuardedRoute)
ACCESS = {
    401: {"description": "인증 정보가 없거나 유효하지 않음"},
    404: {"description": "없거나, 만료되었거나, 다른 사용자의 이사"},
}


def get_offer_store(request: Request) -> OfferStore:
    return request.app.state.offer_store


OfferDep = Annotated[OfferStore, Depends(get_offer_store)]


def _time(seconds: int) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


def vendor_out(row: dict) -> Vendor:
    return Vendor(**{key: row[key] for key in Vendor.model_fields})


def offer_out(row: dict, vendor: dict, current_version: str | None,
              request: dict) -> Offer:
    terms = OfferTerms.model_validate(row["terms"])
    state = row["status"]
    if state == "submitted" and terms.valid_until < today_kst():
        state = "expired"
    return Offer(
        **terms.model_dump(), offer_id=row["offer_id"], version=row["version"],
        request_id=row["request_id"], vendor=vendor_out(vendor), status=state,
        stale=current_version != request["snapshot_hash"], demo=vendor["demo"],
        created_at=_time(row["created_at"]),
    )


def request_out(offers: OfferStore, request: dict, current_version: str | None) -> OfferRequestOut:
    vendors = {}
    shown = []
    for row in offers.offers(request["request_id"]):
        vendor = vendors.get(row["vendor_id"]) or offers.vendor(row["vendor_id"])
        vendors[row["vendor_id"]] = vendor
        shown.append(offer_out(row, vendor, current_version, request))
    shown.sort(key=lambda offer: (offer.status != "submitted", offer.vendor.name))
    state = offers.status(request, len(shown))
    return OfferRequestOut(
        request_id=request["request_id"], status=state,
        inventory_version=request["snapshot_hash"], created_at=_time(request["created_at"]),
        expires_at=_time(request["expires_at"]), demo=request["demo"], offers=shown,
        error="기한 안에 도착한 업체 제안이 없어요. 다시 요청해 주세요."
        if state == "expired" else None,
    )


def _current_version(moves, analyses, move_id: str) -> str | None:
    snapshot = move_snapshot(moves, analyses, move_id)
    return snapshot_version(snapshot) if snapshot else None


@router.post(
    "/{move_id}/offer-requests",
    status_code=status.HTTP_201_CREATED,
    summary="업체 제안 요청 (SC-11)",
    description=(
        "확정한 이삿짐 목록과 이사 조건(주소·층·승강기·사다리차·일정)을 업체에 보내 제안을 "
        "요청한다. 보낸 내용은 그대로 저장되어 제안의 기준(`inventory_version`)이 된다. "
        "`Idempotency-Key`가 같은 재요청은 새로 만들지 않고 처음 요청을 돌려준다(200). "
        "이후 `GET .../offer-requests/{request_id}`를 2~3초마다 조회한다."
    ),
    responses={**ACCESS, 200: {"description": "같은 Idempotency-Key의 기존 요청"},
               409: {"description": "이삿짐 목록을 아직 확정하지 않음"}},
)
def create_offer_request(
    move: AccessibleMove, moves: MoveStoreDep, analyses: AnalysisDep, offers: OfferDep,
    request: Request, response: Response,
    idempotency_key: Annotated[str | None, Header(
        min_length=1, max_length=100, description="같은 요청 재시도 식별자(예: UUID)",
    )] = None,
) -> OfferRequestOut:
    snapshot = move_snapshot(moves, analyses, move.id)
    if snapshot is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "이삿짐 목록을 확정한 뒤에 업체 제안을 받을 수 있어요.")
    row, created = offers.create_request(move.id, snapshot, idempotency_key,
                                         demo=request.app.state.offers_demo)
    if not created:
        response.status_code = status.HTTP_200_OK
    return request_out(offers, row, snapshot_version(snapshot))


@router.get(
    "/{move_id}/offer-requests/{request_id}",
    summary="업체 제안 요청 상태 (SC-11)",
    description="새로고침·재진입 후에도 요청 상태와 도착한 제안을 그대로 돌려준다.",
    responses={**ACCESS, 404: {"description": "없는 요청이거나 다른 사용자의 이사"}},
)
def get_offer_request(
    move: AccessibleMove, request_id: str, moves: MoveStoreDep, analyses: AnalysisDep,
    offers: OfferDep,
) -> OfferRequestOut:
    row = offers.request(move.id, request_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "제안 요청을 찾을 수 없습니다.")
    return request_out(offers, row, _current_version(moves, analyses, move.id))


@router.get(
    "/{move_id}/offers",
    summary="업체 제안 카드 (SC-11)",
    description=(
        "가장 최근 제안 요청과 그 제안들(업체별 최신 버전). 아직 요청하지 않았으면 "
        "`request`가 null이고 `offers`는 빈 목록이다. `demo`가 true인 제안은 시연용 가상 "
        "업체의 것이니 화면에 시연용임을 표시한다. 이 금액은 `estimate`의 참고 예상가와 "
        "다른, 업체가 보낸 금액이다."
    ),
    responses=ACCESS,
)
def list_offers(
    move: AccessibleMove, moves: MoveStoreDep, analyses: AnalysisDep, offers: OfferDep,
) -> OfferList:
    row = offers.latest_request(move.id)
    if row is None:
        return OfferList(request=None, offers=[])
    shown = request_out(offers, row, _current_version(moves, analyses, move.id))
    return OfferList(request=shown, offers=shown.offers)

