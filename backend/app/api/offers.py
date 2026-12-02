from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status

from ..schemas.offers import (
    ContractDraft,
    ContractDraftIn,
    ContractDraftList,
    ContractDraftPatch,
    ContractDraftSummary,
    Offer,
    OfferList,
    OfferRequestOut,
    OfferTerms,
    Vendor,
)
from ..services.contracts import AlreadyFinal, ContractStore, build_contract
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



# --- contract drafts ---

def get_contract_store(request: Request) -> ContractStore:
    return request.app.state.contract_store


ContractDep = Annotated[ContractStore, Depends(get_contract_store)]


FINAL = {"description": "이미 최종 확정한 이사. `detail`은 화면에 그대로 보여 줄 문장"}


def draft_out(row: dict) -> ContractDraft:
    return ContractDraft(**row["content"], draft_id=row["draft_id"], version=row["version"],
                         status=row["status"], created_at=_time(row["created_at"]))


@router.post(
    "/{move_id}/contract-drafts",
    status_code=status.HTTP_201_CREATED,
    summary="계약서 초안 만들기 (SC-11)",
    description=(
        "고른 업체 제안(최신 버전)과 업체가 견적을 낸 목록·조건으로 계약서 초안을 만든다. "
        "고객 성명·연락처와 특약은 함께 보내거나 나중에 PATCH로 채운다. 값이 없는 항목은 "
        "`missing_fields`에 나오며 추측해서 채우지 않는다. 제안이 `stale`이면 "
        "`confirm_stale: true`가 있어야 만든다. 같은 제안으로 다시 만들면 새 초안이 생긴다."
    ),
    responses={**ACCESS, 404: {"description": "이 이사의 제안이 아님"},
               409: {"description": "철회·만료된 제안, 재확인 없이 오래된 제안, "
                                    "또는 이미 최종 확정한 이사"}},
)
def create_contract_draft(
    move: AccessibleMove, body: ContractDraftIn, moves: MoveStoreDep, analyses: AnalysisDep,
    offers: OfferDep, contracts: ContractDep,
) -> ContractDraft:
    offer = offers.offer(body.offer_id)
    request = offers.request_by_id(offer["request_id"]) if offer else None
    if request is None or request["move_id"] != move.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "이 이사의 업체 제안이 아닙니다.")
    vendor = offers.vendor(offer["vendor_id"])
    shown = offer_out(offer, vendor, _current_version(moves, analyses, move.id), request)
    if shown.status != "submitted":
        message = ("업체가 철회한 제안이에요." if shown.status == "withdrawn"
                   else "유효 기한이 지난 제안이에요.")
        raise HTTPException(status.HTTP_409_CONFLICT, message)
    if shown.stale and not body.confirm_stale:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "제안을 받은 뒤 이삿짐 목록이나 이사 조건이 바뀌었어요. 업체에 다시 요청하거나, "
            "제안 당시 기준으로 만들려면 확인해 주세요.",
        )
    content = build_contract(
        request, offer, vendor, customer_name=body.customer_name,
        customer_phone=body.customer_phone, special_terms=body.special_terms,
        based_on_stale_offer=shown.stale,
    )
    try:
        return draft_out(contracts.create(move.id, content))
    except AlreadyFinal as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.get(
    "/{move_id}/contract-drafts",
    summary="받은 계약서 초안 목록 (SC-11, SC-13A)",
    description=(
        "이 이사에서 받은 초안마다 최신 버전 하나를 최근 것부터 돌려준다. 다른 업체로 새 초안을 "
        "만들기 전 확인 창과, 이사 기록의 최종 업체 복원에 쓴다. `final_draft_id`는 최종 확정한 "
        "초안이고, 확정 전이면 null이다."
    ),
    responses=ACCESS,
)
def list_contract_drafts(move: AccessibleMove, contracts: ContractDep) -> ContractDraftList:
    rows, final = contracts.latest_drafts(move.id)
    return ContractDraftList(final_draft_id=final, drafts=[ContractDraftSummary(
        draft_id=row["draft_id"], version=row["version"], status=row["status"],
        offer_id=row["offer_id"], vendor_name=row["content"]["vendor"]["name"],
        total=row["content"]["charges"]["total"], created_at=_time(row["created_at"]),
    ) for row in rows])


@router.get(
    "/{move_id}/contract-drafts/{draft_id}",
    summary="계약서 초안 보기 (SC-11)",
    description="최신 버전을 돌려준다. `version`을 주면 그 버전을 돌려준다.",
    responses={**ACCESS, 404: {"description": "없는 초안 또는 버전"}},
)
def get_contract_draft(
    move: AccessibleMove, draft_id: str, contracts: ContractDep,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> ContractDraft:
    row = contracts.get(move.id, draft_id, version)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "계약서 초안을 찾을 수 없습니다.")
    return draft_out(row)


@router.patch(
    "/{move_id}/contract-drafts/{draft_id}",
    summary="계약서 초안 고치기 (SC-11)",
    description=(
        "고객 성명·연락처·특약을 고친 새 버전을 만든다. 이전 버전은 그대로 남는다. "
        "금액이나 목록이 바뀌었으면 고치지 말고 새 제안으로 초안을 다시 만든다."
    ),
    responses={**ACCESS, 404: {"description": "없는 초안"}, 409: FINAL},
)
def revise_contract_draft(
    move: AccessibleMove, draft_id: str, body: ContractDraftPatch, contracts: ContractDep,
) -> ContractDraft:
    try:
        row = contracts.revise(move.id, draft_id, body.model_dump(exclude_unset=True))
    except AlreadyFinal as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "계약서 초안을 찾을 수 없습니다.")
    return draft_out(row)


@router.post(
    "/{move_id}/contract-drafts/{draft_id}/finalize",
    summary="최종 업체 확정 (SC-13A)",
    description=(
        "실제로 이사한 업체의 초안을 최종으로 확정한다. 확정한 초안은 `status: signed`인 새 "
        "버전이 된다. 같은 초안을 다시 확정하면 같은 결과를 돌려준다(두 번 눌러도 안전). "
        "확정한 뒤에는 이 이사에서 초안을 새로 만들거나 고칠 수 없다(409)."
    ),
    responses={**ACCESS, 404: {"description": "없는 초안"},
               409: {"description": "다른 초안을 이미 확정함. `detail`은 화면에 그대로 보여 줄 "
                                    "문장(예: 이미 A업체로 확정했어요.)"}},
)
def finalize_contract_draft(
    move: AccessibleMove, draft_id: str, contracts: ContractDep,
) -> ContractDraft:
    try:
        row = contracts.finalize(move.id, draft_id)
    except AlreadyFinal as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "계약서 초안을 찾을 수 없습니다.")
    return draft_out(row)
