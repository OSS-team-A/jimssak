"""Internal API for vendors: register vendors, read open requests, send offers.

Protected by a shared key (X-Vendor-Key). Until vendors have their own screen the team uses
it to enter offers received from real companies. Users never call these routes.
"""

import secrets
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from ..schemas.offers import Offer, OfferIn, OfferRequestOut, Vendor, VendorIn, VendorPatch
from ..services.offers import OfferNotAllowed, move_snapshot, snapshot_version
from .offers import OfferDep, offer_out, request_out, vendor_out


def require_vendor_key(
    request: Request,
    x_vendor_key: Annotated[str | None, Header(description="업체 연동 전용 키")] = None,
) -> None:
    expected = request.app.state.vendor_api_key
    if expected is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "업체 연동이 꺼져 있습니다.")
    if not x_vendor_key or not secrets.compare_digest(x_vendor_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "업체 연동 키가 올바르지 않습니다.")


router = APIRouter(prefix="/api/v1/internal", tags=["internal: 업체 연동"],
                   dependencies=[Depends(require_vendor_key)])
CLOSED = {409: {"description": "끝난 요청, 시연 요청, 비활성·시연 업체"}}


class OpenRequest(BaseModel):
    request_id: str
    inventory_version: str
    snapshot: dict = Field(description="확정 이삿짐 목록과 이사 조건(주소·층·승강기·사다리차·일정)")
    created_at: datetime
    expires_at: datetime = Field(description="이 시각까지 제안을 보낼 수 있다")


def _time(seconds: int) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


def _current_version(request: Request, move_id: str) -> str | None:
    state = request.app.state
    snapshot = move_snapshot(state.move_store, state.analysis_store, move_id)
    return snapshot_version(snapshot) if snapshot else None


@router.post("/vendors", status_code=status.HTTP_201_CREATED, summary="업체 등록")
def add_vendor(body: VendorIn, offers: OfferDep) -> Vendor:
    return vendor_out(offers.add_vendor(body.model_dump()))


@router.get("/vendors", summary="업체 목록")
def list_vendors(offers: OfferDep) -> list[Vendor]:
    return [vendor_out(row) for row in offers.vendors()]


@router.patch("/vendors/{vendor_id}", summary="업체 활성·비활성",
              responses={404: {"description": "없는 업체"}})
def update_vendor(vendor_id: str, body: VendorPatch, offers: OfferDep) -> Vendor:
    row = offers.set_vendor_active(vendor_id, body.active)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "업체를 찾을 수 없습니다.")
    return vendor_out(row)


@router.get("/offer-requests", summary="제안을 기다리는 요청")
def open_requests(offers: OfferDep) -> list[OpenRequest]:
    return [OpenRequest(
        request_id=row["request_id"], inventory_version=row["snapshot_hash"],
        snapshot=row["snapshot"], created_at=_time(row["created_at"]),
        expires_at=_time(row["expires_at"]),
    ) for row in offers.open_requests()]


@router.post(
    "/offer-requests/{request_id}/offers",
    status_code=status.HTTP_201_CREATED,
    summary="업체 제안 보내기",
    description=(
        "같은 요청에 같은 업체가 다시 보내면 새 버전이 되고, 이전 버전은 그대로 남는다. "
        "고객 화면에는 최신 버전이 보인다."
    ),
    responses={**CLOSED, 404: {"description": "없는 요청 또는 업체"}},
)
def submit_offer(request_id: str, body: OfferIn, offers: OfferDep, request: Request) -> Offer:
    terms = body.model_dump(mode="json", exclude={"vendor_id"})
    try:
        row = offers.submit_offer(request_id, body.vendor_id, terms)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "요청이나 업체를 찾을 수 없습니다.") from exc
    except OfferNotAllowed as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    offer_request = offers.request_by_id(request_id)
    return offer_out(row, offers.vendor(row["vendor_id"]),
                     _current_version(request, offer_request["move_id"]), offer_request)


@router.post("/offers/{offer_id}/withdraw", summary="업체 제안 철회",
             responses={404: {"description": "없는 제안"}})
def withdraw_offer(offer_id: str, offers: OfferDep, request: Request) -> Offer:
    row = offers.withdraw_offer(offer_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "제안을 찾을 수 없습니다.")
    offer_request = offers.request_by_id(row["request_id"])
    return offer_out(row, offers.vendor(row["vendor_id"]),
                     _current_version(request, offer_request["move_id"]), offer_request)


@router.post("/offer-requests/{request_id}/complete", summary="제안 받기 마감",
             responses={404: {"description": "없는 요청"}})
def complete_request(request_id: str, offers: OfferDep, request: Request) -> OfferRequestOut:
    row = offers.close_request(request_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "요청을 찾을 수 없습니다.")
    return request_out(offers, row, _current_version(request, row["move_id"]))
