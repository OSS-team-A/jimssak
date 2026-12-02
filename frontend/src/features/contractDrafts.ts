import { ApiError } from '../api/client';
import type { ContractDraft, ContractDraftList, ContractDraftSummary } from '../api/offers';

/** 화면에서 쓰는 초안 요약. 서버가 업체 이름을 비워 보내면(null) 대체 문구를 넣는다. */
export type DraftSummary = Omit<ContractDraftSummary, 'vendor_name'> & { vendor_name: string };
const UNKNOWN_VENDOR = '이름 미확인 업체';

/** 서버의 초안 목록을 화면에서 쓰기 좋은 모양으로 바꾼다. 초안은 최근 것이 먼저 오도록 정렬한다. */
export type DraftState = { drafts: DraftSummary[]; finalDraftId: string | null };

export const toDraftState = (list: ContractDraftList): DraftState => ({
  drafts: list.drafts
    .map(draft => ({ ...draft, vendor_name: draft.vendor_name ?? UNKNOWN_VENDOR }))
    .sort((a, b) => b.created_at.localeCompare(a.created_at)),
  finalDraftId: list.final_draft_id,
});

export const finalDraft = (state: DraftState | null) =>
  state?.finalDraftId ? state.drafts.find(draft => draft.draft_id === state.finalDraftId) ?? null : null;

/** 업체(제안)마다 가장 최근 초안 하나. 최종 업체를 고를 때 후보가 된다. */
export function latestDraftPerOffer(state: DraftState | null) {
  const seen = new Set<string>();
  return (state?.drafts ?? []).filter(draft => !seen.has(draft.offer_id) && seen.add(draft.offer_id));
}

/** 다른 업체로 받은 가장 최근 초안. 있으면 새 초안을 만들기 전에 확인을 받는다. */
export const otherOfferDraft = (state: DraftState | null, offerId: string) =>
  state?.drafts.find(draft => draft.offer_id !== offerId) ?? null;

export const withDraft = (state: DraftState | null, contract: ContractDraft, vendorName: string): DraftState => ({
  finalDraftId: state?.finalDraftId ?? null,
  drafts: [{
    draft_id: contract.draft_id, version: contract.version, status: contract.status, offer_id: contract.offer_id,
    vendor_name: contract.vendor.name ?? (vendorName || UNKNOWN_VENDOR), total: contract.charges.total, created_at: contract.created_at,
  }, ...(state?.drafts ?? []).filter(draft => draft.draft_id !== contract.draft_id)],
});

/** 받침이 있으면 '으로', 없거나 ㄹ 받침이면 '로'. */
export function withRo(name: string) {
  const code = name.charCodeAt(name.length - 1) - 0xac00;
  const final = code >= 0 && code <= 11171 ? code % 28 : 0;
  return `${name}${final === 0 || final === 8 ? '로' : '으로'}`;
}

export function draftErrorMessage(cause: unknown, fallback: string) {
  if (cause instanceof ApiError && cause.status === 401) return '로그인이 만료됐어요. 다시 로그인해주세요.';
  if (cause instanceof ApiError && cause.status === 409) return cause.message;
  return fallback;
}
