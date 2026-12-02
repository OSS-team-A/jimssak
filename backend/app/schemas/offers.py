"""SC-11 vendor offers and the contract draft built from the one the user picks.

Offers come from vendors, not from the reference prices of `POST /moves/{id}/estimate`, and
are never mixed with them. In demo mode sample vendors answer, every one marked `demo`.
"""

from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Won = Annotated[int, Field(ge=0, le=100_000_000)]
MoveType = Literal["general", "semi_pack", "full_pack"]
MOVE_TYPE_DOC = "general 일반이사 / semi_pack 반포장이사 / full_pack 포장이사"
RequestStatus = Literal["pending", "partial", "completed", "expired"]
REQUEST_STATUS_DOC = (
    "| 값 | 뜻 |\n"
    "|---|---|\n"
    "| `pending` | 요청함, 아직 도착한 제안 없음(2~3초마다 다시 조회) |\n"
    "| `partial` | 제안이 일부 도착했고 더 올 수 있음 |\n"
    "| `completed` | 제안 받기가 끝남 |\n"
    "| `expired` | 기한 안에 제안이 오지 않음 |"
)


# --- vendors ---

class VendorIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Text = Field(description="상호(법인명)")
    representative: Text | None = Field(default=None, description="대표자")
    business_number: Annotated[
        str, StringConstraints(pattern=r"^\d{3}-\d{2}-\d{5}$")
    ] | None = Field(default=None, description="사업자등록번호. 예: 123-45-67890")
    phone: Annotated[
        str, StringConstraints(pattern=r"^[0-9-]{9,15}$")
    ] | None = Field(default=None, description="전화번호. 숫자와 -만")
    address: Text | None = Field(default=None, description="사업장 주소")


class VendorPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active: bool = Field(description="false면 새 요청에 제안할 수 없음")


class Vendor(BaseModel):
    vendor_id: str
    name: str = Field(description="상호(법인명)")
    representative: str | None = Field(description="대표자. 모르면 null")
    business_number: str | None = Field(description="사업자등록번호. 모르면 null")
    phone: str | None = Field(description="전화번호. 모르면 null")
    address: str | None = Field(description="사업장 주소. 모르면 null")
    active: bool
    demo: bool = Field(description="true면 시연용 가상 업체(실제 회사 아님)")


# --- offers ---

class Charges(BaseModel):
    """계약서 운임 항목(원). 업체가 나누어 주지 않은 항목은 null."""

    model_config = ConfigDict(extra="forbid")

    freight: Won | None = Field(default=None, description="운임")
    packing: Won | None = Field(default=None, description="포장료")
    arrangement: Won | None = Field(default=None, description="정리비")
    storage: Won | None = Field(default=None, description="보관료")
    other: Won | None = Field(default=None, description="기타 비용")


class OfferTerms(BaseModel):
    """업체가 보내는 제안 내용."""

    model_config = ConfigDict(extra="forbid")

    amount: Won = Field(description="제안 총액(원)")
    currency: Literal["KRW"] = "KRW"
    amount_type: Literal["estimate", "fixed"] = Field(
        description="estimate: 방문·현장 확인 후 바뀔 수 있음, fixed: 확정 금액"
    )
    move_type: MoveType = Field(description=MOVE_TYPE_DOC)
    valid_until: date = Field(description="제안 유효 기한(이날까지)")
    included_work: list[Text] = Field(default_factory=list, max_length=10,
                                      description="업체가 하는 일. 예: 큰 짐 포장·운반·배치")
    excluded_work: list[Text] = Field(default_factory=list, max_length=10,
                                      description="포함하지 않는 일")
    customer_work: list[Text] = Field(default_factory=list, max_length=10,
                                      description="고객이 직접 할 일. 예: 잔짐 포장·정리")
    extra_checks: list[Text] = Field(default_factory=list, max_length=10,
                                     description="추가로 확인할 것. 예: 사다리차 비용 포함 여부")
    ladder_included: bool | None = Field(default=None, description="사다리차 비용 포함 여부")
    site_extra_included: bool | None = Field(
        default=None, description="현장 추가비(장거리 이송 등) 포함 여부"
    )
    workers: int | None = Field(default=None, ge=1, le=20, description="작업 인원")
    vehicles: Text | None = Field(default=None, description="운송 차량. 예: 1톤 1대")
    deposit: Won | None = Field(default=None, description="계약금")
    balance: Won | None = Field(default=None, description="잔금")
    charges: Charges = Field(default_factory=Charges, description="운임 세부 항목")
    memo: Annotated[str, StringConstraints(max_length=500)] | None = Field(
        default=None, description="업체 메모"
    )


class OfferIn(OfferTerms):
    """업체 제안 보내기(내부 API). 같은 요청에 같은 업체가 다시 보내면 새 버전이 된다."""

    vendor_id: str = Field(min_length=1)


class Offer(OfferTerms):
    offer_id: str
    version: int = Field(description="제안 버전. 업체가 고치면 올라간다")
    request_id: str
    vendor: Vendor
    status: Literal["submitted", "withdrawn", "expired"] = Field(
        description="submitted 유효 / withdrawn 업체가 철회 / expired 유효 기한 지남"
    )
    stale: bool = Field(
        description=(
            "true면 이 제안 뒤에 이삿짐 목록이나 이사 조건이 바뀜. 계약서 초안을 만들려면 "
            "재확인(`confirm_stale`)이 필요하다"
        )
    )
    demo: bool = Field(description="true면 시연용 가상 업체의 제안(실제 견적 아님)")
    created_at: datetime


class OfferRequestOut(BaseModel):
    request_id: str
    status: RequestStatus = Field(description=REQUEST_STATUS_DOC)
    inventory_version: str = Field(
        description="요청에 담은 확정 목록·이사 조건의 스냅샷 버전. 제안의 기준이다"
    )
    created_at: datetime
    expires_at: datetime = Field(description="이 시각까지 업체 제안을 받는다")
    demo: bool = Field(description="true면 시연용 가상 업체들이 답한다")
    offers: list[Offer] = Field(description="도착한 제안(최신 버전). 0건이면 빈 목록")
    error: str | None = Field(default=None, description="요청이 끝난 이유 등 안내. 없으면 null")


class OfferList(BaseModel):
    request: OfferRequestOut | None = Field(description="가장 최근 제안 요청. 없으면 null")
    offers: list[Offer] = Field(description="그 요청의 제안(최신 버전). 없으면 빈 목록")


# --- contract drafts ---

CustomerName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                                max_length=50)]
CustomerPhone = Annotated[str, StringConstraints(pattern=r"^[0-9-]{9,15}$")]
SpecialTerms = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]


class ContractDraftIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offer_id: str = Field(min_length=1, description="고른 업체 제안")
    customer_name: CustomerName | None = Field(default=None, description="고객 성명")
    customer_phone: CustomerPhone | None = Field(default=None, description="고객 연락처")
    special_terms: SpecialTerms | None = Field(default=None, description="기타 특약사항")
    confirm_stale: bool = Field(
        default=False,
        description=(
            "제안 뒤에 목록이나 조건이 바뀐 것(`stale`)을 알고도 그 제안으로 만들 때 true. "
            "계약서는 업체가 견적을 낸 기준(요청 때의 목록·조건)으로 만들어진다"
        ),
    )


class ContractDraftPatch(BaseModel):
    """보낸 항목만 바꾼 새 버전을 만든다. null을 보내면 그 값을 지운다."""

    model_config = ConfigDict(extra="forbid")

    customer_name: CustomerName | None = None
    customer_phone: CustomerPhone | None = None
    special_terms: SpecialTerms | None = None


class ContractParty(BaseModel):
    name: str | None
    phone: str | None
    address: str | None


class ContractVendor(ContractParty):
    representative: str | None
    business_number: str | None


class ContractMove(BaseModel):
    pickup_date: date | None = Field(description="인수일(짐 빼는 날)")
    start_time: str | None = Field(description="시작 시각 HH:MM")
    delivery_date: date | None = Field(description="인도일(짐 받는 날)")
    origin: str | None = Field(description="발송지 주소")
    destination: str | None = Field(description="배송지 주소")


class ContractItem(BaseModel):
    label_ko: str
    quantity: int
    dimensions_cm: dict
    notes: str | None


class ContractWork(BaseModel):
    move_type: MoveType = Field(description=MOVE_TYPE_DOC)
    workers: int | None
    vehicles: str | None
    included_work: list[str]
    excluded_work: list[str]
    customer_work: list[str]
    extra_checks: list[str]
    ladder_included: bool | None


class ContractCharges(Charges):
    total: int = Field(description="합계액(업체 제안 총액)")


MISSING_DOC = (
    "값이 없어 계약서에 '확인 필요'로 표시할 항목. 추측해서 채우지 않는다. 예: "
    "`customer.name`, `customer.phone`, `vendor.business_number`, `charges.freight`, `deposit`"
)


class ContractDraft(BaseModel):
    draft_id: str
    version: int = Field(description="초안 버전. 고객 정보·특약을 고치면 올라간다")
    status: Literal["draft", "reviewed", "signed", "cancelled"] = "draft"
    offer_id: str
    offer_version: int = Field(description="초안을 만든 업체 제안의 버전")
    request_id: str
    inventory_version: str = Field(description="업체가 견적을 낸 목록·조건의 스냅샷 버전")
    based_on_stale_offer: bool = Field(
        description="true면 목록·조건이 바뀐 뒤 고객이 재확인하고 만든 초안"
    )
    demo: bool = Field(description="true면 시연용 가상 업체의 제안으로 만든 초안")
    amount_type: Literal["estimate", "fixed"]
    customer: ContractParty
    vendor: ContractVendor
    move: ContractMove
    items: list[ContractItem]
    work: ContractWork
    charges: ContractCharges
    deposit: int | None
    balance: int | None
    special_terms: str | None
    missing_fields: list[str] = Field(description=MISSING_DOC)
    created_at: datetime


class ContractDraftSummary(BaseModel):
    draft_id: str
    version: int = Field(description="이 초안의 최신 버전")
    status: Literal["draft", "reviewed", "signed", "cancelled"]
    offer_id: str
    vendor_name: str | None
    total: int = Field(description="계약 총액(원)")
    created_at: datetime = Field(description="최신 버전을 만든 시각")


class ContractDraftList(BaseModel):
    drafts: list[ContractDraftSummary] = Field(description="초안마다 최신 버전 하나, 최근 것 먼저")
    final_draft_id: str | None = Field(
        description="최종 확정한 초안. 확정 전이면 null. "
                    "확정 뒤에는 초안을 새로 만들거나 고칠 수 없다"
    )
