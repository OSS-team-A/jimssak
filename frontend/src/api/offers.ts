import { apiRequest } from './client';

export type VendorOffer = {
  offer_id: string;
  version: number;
  request_id: string;
  vendor: { vendor_id: string; name: string; demo: boolean; representative: string | null; business_number: string | null; phone: string | null; address: string | null; active: boolean };
  amount: number;
  currency: 'KRW';
  amount_type: 'estimate' | 'fixed';
  move_type: 'general' | 'semi_pack' | 'full_pack';
  valid_until: string;
  included_work: string[];
  excluded_work: string[];
  customer_work: string[];
  extra_checks: string[];
  ladder_included: boolean | null;
  site_extra_included: boolean | null;
  workers: number | null;
  vehicles: string | null;
  deposit: number | null;
  balance: number | null;
  charges: { freight: number | null; packing: number | null; arrangement: number | null; storage: number | null; other: number | null };
  memo: string | null;
  status: 'submitted' | 'withdrawn' | 'expired';
  stale: boolean;
  demo: boolean;
  created_at: string;
};

export type OfferRequest = {
  request_id: string;
  status: 'pending' | 'partial' | 'completed' | 'expired';
  inventory_version: string;
  created_at: string;
  expires_at: string;
  demo: boolean;
  offers: VendorOffer[];
  error: string | null;
};

export type OfferList = { request: OfferRequest | null; offers: VendorOffer[] };

export type ContractDraft = {
  draft_id: string;
  version: number;
  status: 'draft' | 'reviewed' | 'signed' | 'cancelled';
  offer_id: string;
  offer_version: number;
  request_id: string;
  inventory_version: string;
  based_on_stale_offer: boolean;
  demo: boolean;
  amount_type: 'estimate' | 'fixed';
  customer: { name: string | null; phone: string | null; address: string | null };
  vendor: { name: string | null; phone: string | null; address: string | null; representative: string | null; business_number: string | null };
  move: { pickup_date: string | null; start_time: string | null; delivery_date: string | null; origin: string | null; destination: string | null };
  items: { label_ko: string; quantity: number; dimensions_cm: Record<string, number | null>; notes: string | null }[];
  work: { move_type: 'general' | 'semi_pack' | 'full_pack'; workers: number | null; vehicles: string | null; included_work: string[]; excluded_work: string[]; customer_work: string[]; extra_checks: string[]; ladder_included: boolean | null };
  charges: { freight: number | null; packing: number | null; arrangement: number | null; storage: number | null; other: number | null; total: number };
  deposit: number | null;
  balance: number | null;
  special_terms: string | null;
  missing_fields: string[];
  created_at: string;
};

const path = (moveId: string) => `/api/v1/moves/${encodeURIComponent(moveId)}`;
const auth = (guestToken: string) => guestToken ? { 'X-Guest-Token': guestToken } : undefined;

export const listOffers = (moveId: string, guestToken: string) =>
  apiRequest<OfferList>(`${path(moveId)}/offers`, { headers: auth(guestToken) });

export const requestOffers = (moveId: string, guestToken: string, idempotencyKey: string) =>
  apiRequest<OfferRequest>(`${path(moveId)}/offer-requests`, { method: 'POST', headers: { ...auth(guestToken), 'Idempotency-Key': idempotencyKey } });

export const getOfferRequest = (moveId: string, guestToken: string, requestId: string) =>
  apiRequest<OfferRequest>(`${path(moveId)}/offer-requests/${encodeURIComponent(requestId)}`, { headers: auth(guestToken) });

export const createContractDraft = (moveId: string, guestToken: string, offerId: string) =>
  apiRequest<ContractDraft>(`${path(moveId)}/contract-drafts`, {
    method: 'POST', headers: { ...auth(guestToken), 'Content-Type': 'application/json' },
    body: JSON.stringify({ offer_id: offerId }),
  });

export const getContractDraft = (moveId: string, guestToken: string, draftId: string) =>
  apiRequest<ContractDraft>(`${path(moveId)}/contract-drafts/${encodeURIComponent(draftId)}`, { headers: auth(guestToken) });

/*
 * 아래 두 API는 #142에서 가정한 백엔드 계약이다. 서버에 아직 없으므로 호출하면 실패(목록 405, 확정 404)하며,
 * 화면은 실패를 그대로 안내하고 확정됐다고 표시하지 않는다.
 */
export type ContractDraftSummary = {
  draft_id: string;
  version: number;
  status: ContractDraft['status'];
  offer_id: string;
  vendor_name: string;
  total: number;
  created_at: string;
};

export type ContractDraftList = { drafts: ContractDraftSummary[]; final_draft_id: string | null };

export const listContractDrafts = (moveId: string, guestToken: string) =>
  apiRequest<ContractDraftList>(`${path(moveId)}/contract-drafts`, { headers: auth(guestToken) });

export const finalizeContractDraft = (moveId: string, guestToken: string, draftId: string) =>
  apiRequest<ContractDraft>(`${path(moveId)}/contract-drafts/${encodeURIComponent(draftId)}/finalize`, {
    method: 'POST', headers: auth(guestToken),
  });
