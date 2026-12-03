import { useEffect, useRef, useState, type FormEvent } from 'react';
import { BrandHeader } from '../components/common/BrandHeader';
import { Button } from '../components/common/Button';
import { InventoryDeleteDialog } from '../components/common/InventoryDeleteDialog';
import { getMove, updateMove } from '../api/moves';
import { AnalysisPhoto } from '../components/common/AnalysisPhoto';
import { applyMoveChat, sendMoveChat, type ChatReply } from '../api/chat';
import { createMoveEstimate, type EstimateCards, type MoveEstimate } from '../api/estimates';
import { hasSession } from '../api/auth';
import { ApiError } from '../api/client';
import { closeInventory, navigate, openHistoryFromChat, routes } from '../app/routes';
import { navigateReview, useReview, type ReviewDraft } from '../features/review';
import { inventorySize } from '../features/inventoryMeasurements';
import { downloadReviewPdf } from '../features/reviewPdf';
import { downloadContractPdf } from '../features/contractPdf';
import { createContractDraft, finalizeContractDraft, getContractDraft, getOfferRequest, listContractDrafts, listOffers, requestOffers, type OfferRequest, type VendorOffer } from '../api/offers';
import { draftErrorMessage, finalDraft, latestDraftPerOffer, otherOfferDraft, toDraftState, withDraft, withRo, type DraftState, type DraftSummary } from '../features/contractDrafts';
import { nextMoveCondition, placeForConditionPatch, type ConditionAnswer } from '../features/moveConditionAdapter';
import type { Inventory, MoveSnapshot } from '../types/move';
import chatAvatar from '../assets/chat-avatar.svg';
import listIcon from '../assets/chat-list.svg';
import sendIcon from '../assets/chat-send.svg';
import downloadIcon from '../assets/chat-download.svg';
import activeDownloadIcon from '../assets/chat-download-active.svg';
import contractIcon from '../assets/chat-contract.svg';
import contractDisabledIcon from '../assets/chat-contract-disabled.svg';
import chevronIcon from '../assets/chat-chevron.svg';
import rowChevronIcon from '../assets/chat-row-chevron.svg';
import inventoryCloseIcon from '../assets/inventory-close.svg';
import inventoryChevronDown from '../assets/inventory-chevron-down.svg';
import inventoryMinusIcon from '../assets/inventory-minus.svg';
import inventoryPlusIcon from '../assets/inventory-plus.svg';

const questions = [
  { title: '빠진 물품이 있나요?', description: '영상에 나오지 않은 물품을 목록에서 추가해주세요.', example: '“모니터 27인치 추가해줘.”', skip: '빠진 물품 없어요' },
  { title: '목록에서 제외할 물품이 있나요?', description: '이사하지 않는 물품은 목록에서 수량을 0개로 바꿔주세요.', example: '“세탁기는 이사하지 않아요.”', skip: '제외할 물품 없어요' },
  { title: '이사할 때 알아두면 좋을 점이 있나요?', description: '무거운 물품이나 트럭 진입 제한, 짐을 빼는 날과 받는 날이 다른 경우를 알려주세요.', example: '“침대가 돌침대예요. 짐을 빼고 이틀 뒤에 받아야 해요.”', skip: '특이사항 없어요' },
];
const demoNotice = '서버에서 제공한 예시 목록이에요. 실제 촬영한 물품과 다를 수 있어요.';
export type PdfNoticeState = { kind: 'success' | 'error' | 'unavailable'; message?: string };

function pdfUnavailableReason(ready: boolean, demo: boolean, inventory: Inventory | null, total: number, selected: ReviewDraft['selectedMoveType'] | undefined, estimateStep: boolean) {
  if (!ready) return '영상 분석 결과와 이삿짐 목록이 준비되면 명세서를 받을 수 있어요.';
  if (demo) return '현재 목록은 예시 데이터예요. 실제 영상 분석 결과가 준비되면 명세서를 받을 수 있어요.';
  if (total === 0) return '이삿짐 목록에 물품을 추가하고 목록을 확인하면 명세서를 받을 수 있어요.';
  if (inventory?.status !== 'confirmed' || !estimateStep) return '이삿짐 목록과 이사 조건을 확인하고 예상 비용을 비교하면 명세서를 받을 수 있어요.';
  if (!selected) return '이사 유형을 선택하면 명세서를 받을 수 있어요.';
  return '명세서를 아직 받을 수 없어요. 잠시 후 다시 시도해주세요.';
}

const hasSizeInMessage = (message: string) => /\d+(?:\.\d+)?\s*(?:mm|cm|인치|inch)|\d+(?:\.\d+)?\s*[x×*]\s*\d+|(?:가로|세로|깊이|높이)\s*\d+/i.test(message);
const APPLY_PROPOSAL_TEXT = '이대로 반영해주세요.';
const CANCEL_PROPOSAL_TEXT = '반영하지 않을래요.';
const isAddOnlyProposal =(reply: ChatReply) => Boolean(reply.proposal_id && reply.summary.length)
  && reply.summary.every(line => /^.+\s\d+개 추가(?:\s*·.*)?$/.test(line));


function ReviewGate({ loading, error, hasMove, completed, onRetry }: { loading: boolean; error: string; hasMove: boolean; completed: boolean; onRetry: () => void }) {
  return <div className="review-gate">
    <p>{loading ? '분석 결과를 불러오고 있어요.' : error || (!hasMove ? '저장된 이사 정보가 없어요.' : !completed ? '영상 분석이 완료되면 이삿짐 목록을 확인할 수 있어요.' : '')}</p>
    {!loading && <Button variant="secondary" onClick={error && !error.includes('만료') ? onRetry : () => navigate(error.includes('만료') ? routes.login : hasMove ? routes.analysis : routes.capture)}>{error && !error.includes('만료') ? '다시 시도하기' : error.includes('만료') ? '로그인하기' : hasMove ? '분석 화면으로 돌아가기' : '촬영 준비로 돌아가기'}</Button>}
  </div>;
}

function InventorySummaryCard({ inventory, onOpen }: { inventory: Inventory | null; onOpen: () => void }) {
  const items = inventory?.items.filter(item => item.quantity > 0) ?? [];
  const total = inventory?.total_quantity ?? 0;
  return <button className="review-summary" type="button" onClick={onOpen}>
    <span className="review-summary-title">이삿짐 목록<img src={chevronIcon} alt="" /></span>
    {items.slice(0, 5).map(item => <span className="review-summary-row" key={item.item_id}><span>{item.label_ko}</span><strong>{item.quantity}개</strong><img src={rowChevronIcon} alt="" /></span>)}
    {total === 0 && <span className="review-summary-empty">분석에서 찾은 물품이 없어요.</span>}
    <span className="review-summary-count">총 {total}개 · 누르면 자세히 볼 수 있어요</span>
  </button>;
}

/** 텍스트 링크 옆 ↗ 화살표. 글자(↗︎)는 기기마다 다른 글꼴로 그려져 깨져 보여서, Figma의 Pretendard 글리프 모양을 SVG로 그린다. */
function LinkArrow() {
  return <svg className="review-link-arrow" width="10" height="10" viewBox="0 0 10 10" fill="none" aria-hidden="true"><path d="M2 8 8 2M3.2 2H8v4.8" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

export function ChatFooter({ canDownload, onPdf, onInventory, inventoryLabel = '이삿짐 목록 보러가기', onContract, contractReady = false }: { canDownload: boolean; onPdf: () => void; result?: boolean; onInventory?: () => void; inventoryLabel?: string; onContract?: () => void; contractReady?: boolean }) {
  return <div className="review-chat-footer">
    <div className="review-footer-tabs">
      <button type="button" className="review-footer-inventory" onClick={onInventory ?? (() => navigateReview(routes.inventory))}><img src={listIcon} alt="" />{inventoryLabel}</button>
      <button type="button" className={canDownload ? 'review-pdf-ready' : ''} onClick={onPdf} aria-disabled={!canDownload}><img src={canDownload ? activeDownloadIcon : downloadIcon} alt="" />이삿짐 명세서 PDF 받기</button>
      <button type="button" className={contractReady ? 'review-contract-ready' : ''} onClick={onContract} aria-disabled={!contractReady}>{contractReady ? <img src={contractIcon} className="review-contract-icon" alt="" /> : <img src={contractDisabledIcon} className="review-contract-icon--disabled" alt="" />}업체 계약서 초안 받기</button>
    </div>
  </div>;
}

export function PdfNotice({ guest, notice, onClose }: { guest: boolean; notice: PdfNoticeState; onClose: () => void }) {
  return <div className="review-dialog-backdrop" onClick={onClose}><div className="review-dialog review-pdf-dialog" role="dialog" aria-modal="true" aria-labelledby="review-pdf-title" onClick={event => event.stopPropagation()}>
    <h2 id="review-pdf-title">{notice.kind === 'unavailable' ? '명세서를 아직 받을 수 없어요' : notice.kind === 'error' ? '명세서를 만들지 못했어요' : '이삿짐 명세서를 받았어요'}</h2>
    <p>{notice.kind !== 'success' ? notice.message : (guest ? <>업체에 보내 견적을 문의해보세요.<br />이사 후에도 확인하려면 로그인해 이사 기록을 저장해 주세요.</> : <>명세서를 업체에 보내 견적을 문의해보세요.<br />이사 후에는 나의 이사 기록에서 물품을 확인할 수 있어요.</>)}</p>
    <button type="button" onClick={onClose}>확인</button>
  </div></div>;
}

export function ContractNotice({ notice, onClose }: { notice: PdfNoticeState; onClose: () => void }) {
  const title = notice.kind === 'success' ? '계약서 초안이 도착했어요' : notice.kind === 'error' ? '계약서 초안을 만들지 못했어요' : '계약서 초안을 아직 받을 수 없어요';
  return <div className="review-dialog-backdrop" onClick={onClose}><div className="review-dialog review-pdf-dialog" role="dialog" aria-modal="true" aria-labelledby="contract-notice-title" onClick={event => event.stopPropagation()}>
    <h2 id="contract-notice-title">{title}</h2>
    <p>{notice.kind === 'success' ? hasSession() ? '계약 내용을 검토하고 필요한 부분을 수정해 주세요. 변경한 내용은 업체와 함께 확인해 주세요.' : '계약 내용을 확인하고, 수정이 필요한 부분은 업체와 협의해 주세요. 이사 후에도 확인하려면 로그인해 이사 기록을 저장해 주세요.' : notice.message}</p>
    <button type="button" onClick={onClose}>확인</button>
  </div></div>;
}

function ConfirmDialog({ title, message, confirm, onConfirm, onClose }: { title: string; message: string; confirm: string; onConfirm: () => void; onClose: () => void }) {
  return <div className="review-dialog-backdrop" onClick={onClose}><div className="review-dialog review-pdf-dialog review-confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="confirm-dialog-title" onClick={event => event.stopPropagation()}>
    <h2 id="confirm-dialog-title">{title}</h2>
    <p>{message}</p>
    <div className="review-dialog-actions">
      <Button onClick={onConfirm}>{confirm}</Button>
      <Button variant="secondary" onClick={onClose}>취소</Button>
    </div>
  </div></div>;
}

/** 이사 완료로 넘어갈 때 최종 업체를 확정한다. 확정 API가 실패하면 확정됐다고 표시하지 않는다. */
function FinalizeDialog({ candidates, onFinalize, onLater, onClose }: { candidates: DraftSummary[]; onFinalize: (draftId: string) => Promise<void>; onLater: () => void; onClose: () => void }) {
  const [selected, setSelected] = useState(candidates[0]?.draft_id ?? '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const single = candidates.length === 1 ? candidates[0] : null;
  async function confirm() {
    if (!selected || busy) return;
    setBusy(true);
    setError('');
    try { await onFinalize(selected); }
    catch (cause) { setError(draftErrorMessage(cause, '최종 업체를 확정하지 못했어요. 잠시 후 다시 시도해주세요.')); }
    finally { setBusy(false); }
  }
  return <div className="review-dialog-backdrop" onClick={busy ? undefined : onClose}><div className="review-dialog review-pdf-dialog review-confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="finalize-dialog-title" onClick={event => event.stopPropagation()}>
    <h2 id="finalize-dialog-title">{single ? `${withRo(single.vendor_name)} 이사하셨나요?` : '어느 업체로 이사하셨나요?'}</h2>
    <p>확정하면 이사 기록에 이 업체의 계약서 초안이 남고, 다른 업체로 바꿀 수 없어요.</p>
    {!single && <div className="review-final-options" role="radiogroup" aria-label="최종 업체">
      {candidates.map(candidate => <label key={candidate.draft_id} className={selected === candidate.draft_id ? 'selected' : ''}>
        <input type="radio" name="final-draft" value={candidate.draft_id} checked={selected === candidate.draft_id} disabled={busy} onChange={() => setSelected(candidate.draft_id)} />
        <strong>{candidate.vendor_name}</strong><span>{candidate.total.toLocaleString('ko-KR')}원</span>
      </label>)}
    </div>}
    {error && <p className="review-dialog-error" role="alert">{error}</p>}
    <div className="review-dialog-actions">
      <Button disabled={busy || !selected} onClick={() => void confirm()}>{busy ? '확정하는 중...' : single ? `네, ${withRo(single.vendor_name)} 확정할게요` : '이 업체로 확정하기'}</Button>
      <Button variant="secondary" disabled={busy} onClick={onLater}>나중에 정하기</Button>
    </div>
  </div></div>;
}

function EstimateConversation({ total, estimateKey, selected, pdfEnabled, onSelect, onPdf }: {
  total: number;
  /** 확정된 목록의 판(revision). 목록이 편집 중이면 null이고, 다시 확정되면 예상 비용을 새로 계산한다. */
  estimateKey: number | null;
  selected: ReviewDraft['selectedMoveType'];
  pdfEnabled: boolean;
  onSelect: (type: NonNullable<ReviewDraft['selectedMoveType']>) => void;
  onPdf: () => void;
}) {
  const [estimate, setEstimate] = useState<MoveEstimate | null>(null);
  const [estimateError, setEstimateError] = useState('');
  const [estimateLoading, setEstimateLoading] = useState(true);
  const [retryEstimate, setRetryEstimate] = useState(0);
  useEffect(() => {
    let active = true;
    const raw = sessionStorage.getItem('jimssak-member-move') || sessionStorage.getItem('jimssak-guest-move');
    let move: { move_id: string; guest_token: string } | null = null;
    try { move = raw ? JSON.parse(raw) as { move_id: string; guest_token: string } : null; } catch { /* No active move. */ }
    if (!move) { setEstimateLoading(false); setEstimateError('이사 정보를 찾을 수 없어요.'); return; }
    // 채팅으로 목록을 고치는 동안에는 목록이 확정 전이라 계산할 수 없다. 다시 확정되면 이 효과가 다시 돈다.
    if (estimateKey === null) { setEstimate(null); setEstimateError(''); setEstimateLoading(true); return; }
    setEstimateLoading(true);
    void createMoveEstimate(move.move_id, move.guest_token).then(result => {
      if (active) { setEstimate(result); setEstimateError(''); }
    }).catch(cause => {
      if (active) { setEstimate(null); setEstimateError(cause instanceof ApiError && cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : cause instanceof ApiError && cause.status === 409 ? cause.message : '예상 비용을 계산하지 못했어요. 다시 시도해주세요.'); }
    }).finally(() => { if (active) setEstimateLoading(false); });
    return () => { active = false; };
  }, [retryEstimate, estimateKey]);

  const priceRange = (type: keyof EstimateCards) => {
    if (!estimate) return estimateKey === null ? '확인 중' : estimateLoading ? '계산 중' : '비용 확인 전';
    const prices = [estimate.ajd[type], estimate.yes2404[type]];
    const min = Math.min(...prices); const max = Math.max(...prices);
    const lowerWon = `${Math.floor(min / 10000)}만원`;
    const upperWon = `${Math.ceil(max / 10000)}만원`;
    return lowerWon === upperWon ? `약 ${lowerWon}` : `약 ${lowerWon}~${upperWon}`;
  };
  return <>
    <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
    <h1>이사 유형별 예상 비용</h1><p>{estimate ? '확인한 이삿짐 목록과 이사 조건을 기준으로 비교했어요.' : estimateKey === null ? '바뀐 목록을 반영하면 예상 비용을 다시 계산해요.' : estimateLoading ? '예상 비용을 계산하고 있어요.' : '예상 비용을 확인하지 못했어요. 확인한 목록으로 업체에 견적을 문의해 주세요.'}</p>
    <div className="review-result-summary"><strong>검토한 이삿짐 {total}개</strong><p>목록과 이사 조건을 확인하고 있어요.</p></div>
    <div className="review-result-card"><strong>이사 유형</strong>
      {([
        { id: 'standard', priceKey: 'general', name: '일반 이사', description: '운반 중심 · 포장과 정리는 직접 해요' },
        { id: 'semi', priceKey: 'semi_pack', name: '반포장 이사', description: '큰 짐 포장과 운반 · 잔짐 정리는 직접 해요' },
        { id: 'full', priceKey: 'full_pack', name: '포장 이사', description: '포장부터 운반·정리까지 맡겨요' },
      ] as const).map(option => <button type="button" key={option.id} className={`review-move-option${selected === option.id ? ' selected' : ''}`} aria-pressed={selected === option.id} onClick={() => onSelect(option.id)}>
        <span><strong>{option.name}</strong><b>{priceRange(option.priceKey)}</b></span><small>{option.description}</small>
      </button>)}
      <p>{estimate ? '아정당·예스2404의 공개 요금표를 참고해 계산한 이사 유형별 견적 예상가예요. 실제 견적은 업체에 확인해 주세요.' : '실제 비용은 이사업체와 확인해주세요.'}</p>
      {estimateError && <p className="review-local-note" role="alert">{estimateError} <button type="button" onClick={() => setRetryEstimate(count => count + 1)}>다시 시도하기</button></p>}
    </div>
    <div className="review-result-help"><strong>같은 짐을 다시 입력하지 않아도 돼요</strong><p>확인한 명세서를 내려받아 여러 업체에 전달하고 실제 금액을 문의하세요.</p></div>
    <Button aria-disabled={!pdfEnabled} onClick={onPdf}>이삿짐 명세서 PDF 받기</Button>
  </>;
}

export function ChatPage() {
  const { move, analysis, inventory, draft, loading, error, items, added, total, estimateKey, updateDraft, confirmList, prepareChat, setChatInventory, refreshInventory, retry } = useReview();
  const [message, setMessage] = useState('');
  const [pendingText, setPendingText] = useState('');
  const [chatError, setChatError] = useState('');
  const [sending, setSending] = useState(false);
  const [pdfNotice, setPdfNotice] = useState<PdfNoticeState | null>(null);
  const [contractNotice, setContractNotice] = useState<PdfNoticeState | null>(null);
  const [offerRequest, setOfferRequest] = useState<OfferRequest | null>(null);
  const [offerError, setOfferError] = useState('');
  const [offerBusy, setOfferBusy] = useState(false);
  const [offerRetry, setOfferRetry] = useState(0);
  const [drafts, setDrafts] = useState<DraftState | null>(null);
  const [draftsError, setDraftsError] = useState('');
  const [draftsRetry, setDraftsRetry] = useState(0);
  const [switchConfirm, setSwitchConfirm] = useState<{ from: string; to: VendorOffer } | null>(null);
  const [finalizeOpen, setFinalizeOpen] = useState(false);
  const [contractBusy, setContractBusy] = useState(false);
  const [animatedReplyKey, setAnimatedReplyKey] = useState<string | null>(null);
  const [delayedStep, setDelayedStep] = useState<number | null>(null);
  const [moveSnapshot, setMoveSnapshot] = useState<MoveSnapshot | null>(null);
  const [conditionBusy, setConditionBusy] = useState(false);
  const [conditionError, setConditionError] = useState('');
  const scrollRef = useRef<HTMLDivElement>(null);
  const hasScrolledRef = useRef(false);
  const step = Math.min(draft?.step ?? 0, 7);
  const ready = analysis?.status === 'completed' && !!draft;
  const canDownload = ready && !analysis?.demo && inventory?.status === 'confirmed' && total > 0 && step >= 5 && !!draft.selectedMoveType;
  const condition = moveSnapshot && draft ? nextMoveCondition(moveSnapshot, draft.conditionAnswers ?? []) : null;

  useEffect(() => {
    if (!move || !ready || step < 6) return;
    let active = true;
    const refresh = async () => {
      try {
        const response = offerRequest?.request_id
          ? await getOfferRequest(move.move_id, move.guest_token, offerRequest.request_id)
          : (await listOffers(move.move_id, move.guest_token)).request;
        if (!active) return;
        setOfferRequest(response);
        setOfferError('');
        if (response?.offers.some(offer => offer.status === 'submitted') && step < 7) {
          setDelayedStep(7);
          updateDraft(current => ({ ...current, offerRequested: true, step: 7 }));
        }
      } catch (cause) {
        if (active) setOfferError(cause instanceof ApiError && cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : '업체 제안을 불러오지 못했어요. 다시 시도해주세요.');
      }
    };
    void refresh();
    const timer = window.setInterval(() => {
      if (offerRequest && (offerRequest.status === 'pending' || offerRequest.status === 'partial')) void refresh();
    }, 2500);
    return () => { active = false; window.clearInterval(timer); };
  }, [move, ready, step, offerRequest?.request_id, offerRequest?.status, offerRetry]);

  // 예상 비용 단계부터는 목록이 확정돼 있어야 견적·명세서·업체 요청이 된다. 채팅은 보낼 때 목록을 편집 상태로
  // 열기 때문에, 대화가 끝나고 반영 대기 중인 변경안도 없으면(되묻기·실패·취소 포함) 다시 확정한다.
  useEffect(() => {
    if (!ready || step < 5 || sending || draft?.pendingProposal || inventory?.status !== 'draft') return;
    void confirmList();
  }, [ready, step, sending, draft?.pendingProposal, inventory?.status]);

  async function onRequestOffers() {
    if (!move || offerBusy) return;
    setOfferBusy(true);
    setOfferError('');
    const key = `jimssak-offer-request-key-${move.move_id}`;
    const idempotencyKey = sessionStorage.getItem(key) || crypto.randomUUID();
    sessionStorage.setItem(key, idempotencyKey);
    try {
      const response = await requestOffers(move.move_id, move.guest_token, idempotencyKey);
      setOfferRequest(response);
      updateDraft(current => ({ ...current, offerRequested: true, selectedOfferId: null, step: response.offers.some(offer => offer.status === 'submitted') ? 7 : 6 }));
      sessionStorage.removeItem(key);
    } catch (cause) {
      setOfferError(cause instanceof ApiError && cause.status === 409 ? cause.message : cause instanceof ApiError && cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : '업체 제안을 요청하지 못했어요. 다시 시도해주세요.');
    } finally { setOfferBusy(false); }
  }

  useEffect(() => {
    if (!move || !ready || step < 4) return;
    let active = true;
    void getMove(move.move_id, move.guest_token).then(snapshot => {
      if (active) { setMoveSnapshot(snapshot); setConditionError(''); }
    }).catch(() => { if (active) setConditionError('이사 조건을 불러오지 못했어요. 다시 시도해주세요.'); });
    return () => { active = false; };
  }, [move, ready, step]);

  async function answerCondition(value: string) {
    if (!move || !moveSnapshot || !draft || !condition || conditionBusy) return;
    setConditionBusy(true);
    setConditionError('');
    try {
      const { side, field } = condition;
      const answer: ConditionAnswer = { side, field, value };
      if (value !== 'unknown') {
        const patched = await updateMove(move.move_id, move.guest_token, {
          [side]: placeForConditionPatch(moveSnapshot, side, field, value),
        });
        setMoveSnapshot(patched);
      }
      updateDraft(current => ({ ...current, conditionAnswers: [...(current.conditionAnswers ?? []), answer] }));
      // 답하면 다음 질문(또는 견적 비교 안내)이 화면 위쪽에 오도록 그 위치로 스크롤한다.
      setAnimatedReplyKey(`condition-prompt-${(draft.conditionAnswers?.length ?? 0) + 1}`);
      setConditionError('');
      setMessage('');
    } catch (cause) {
      setConditionError(cause instanceof ApiError && cause.status === 401
        ? '로그인이 만료됐어요. 다시 로그인해주세요.' : '이사 조건을 저장하지 못했어요. 다시 시도해주세요.');
    } finally { setConditionBusy(false); }
  }

  async function onPdf() {
    if (!move || !draft || !canDownload) {
      setPdfNotice({ kind: 'unavailable', message: pdfUnavailableReason(ready, !!analysis?.demo, inventory, total, draft?.selectedMoveType, step >= 5) });
      return;
    }
    try {
      await downloadReviewPdf({ moveId: move.move_id, guestToken: move.guest_token, draft, items, added });
      setPdfNotice({ kind: 'success' });
      if (step < 6) {
        setDelayedStep(6);
        updateDraft(current => ({ ...current, pdfDownloaded: true, step: 6 }));
      }
    } catch (cause) { setPdfNotice({ kind: 'error', message: cause instanceof Error ? cause.message : '잠시 후 다시 시도해주세요.' }); }
  }

  // 받은 계약서 초안과 최종 업체는 서버 기준으로 복원한다(새로고침·다른 기기에서도 같게).
  useEffect(() => {
    if (!move || !ready || step < 7) return;
    let active = true;
    listContractDrafts(move.move_id, move.guest_token)
      .then(list => { if (active) { setDrafts(toDraftState(list)); setDraftsError(''); } })
      .catch(cause => { if (active) setDraftsError(draftErrorMessage(cause, '받은 계약서 초안 기록을 불러오지 못했어요.')); });
    return () => { active = false; };
  }, [move, ready, step, draftsRetry]);

  const finalContract = finalDraft(drafts);

  async function onContractPdf(confirmed = false) {
    if (!move || contractBusy) return;
    if (finalContract) {
      setContractBusy(true);
      try {
        await downloadContractPdf(await getContractDraft(move.move_id, move.guest_token, finalContract.draft_id));
        setContractNotice({ kind: 'success' });
      } catch (cause) { setContractNotice({ kind: 'error', message: draftErrorMessage(cause, '계약서 초안을 내려받지 못했어요. 다시 시도해주세요.') }); }
      finally { setContractBusy(false); }
      return;
    }
    if (!draft?.pdfDownloaded || !draft.selectedOfferId) {
      setContractNotice({ kind: 'unavailable', message: '명세서를 받은 뒤 업체 제안을 선택하면 계약서 초안을 받을 수 있어요.' });
      return;
    }
    const offer = offerRequest?.offers.find(item => item.offer_id === draft.selectedOfferId);
    if (!offer || offer.status !== 'submitted') { setContractNotice({ kind: 'error', message: '선택한 업체 제안을 다시 확인해주세요.' }); return; }
    if (offer.stale) { setContractNotice({ kind: 'unavailable', message: '제안 후 이삿짐 목록이나 이사 조건이 바뀌었어요. 업체 제안을 다시 받아주세요.' }); return; }
    const previous = otherOfferDraft(drafts, offer.offer_id);
    if (previous && !confirmed) { setSwitchConfirm({ from: previous.vendor_name, to: offer }); return; }
    setContractBusy(true);
    try {
      const contract = await createContractDraft(move.move_id, move.guest_token, offer.offer_id);
      setDrafts(current => withDraft(current, contract, offer.vendor.name));
      await downloadContractPdf(contract);
      setContractNotice({ kind: 'success' });
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 409) setDraftsRetry(value => value + 1);
      setContractNotice({ kind: 'error', message: cause instanceof ApiError && cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : cause instanceof Error ? cause.message : '계약서 초안을 만들지 못했어요.' });
    } finally { setContractBusy(false); }
  }

  function onCompleteMove() {
    // 받은 초안이 없거나 이미 확정했으면 확정할 것이 없으므로 바로 이사 기록으로 간다.
    if (finalContract || !drafts?.drafts.length) { openHistoryFromChat(); return; }
    setFinalizeOpen(true);
  }

  async function onFinalize(draftId: string) {
    if (!move) return;
    await finalizeContractDraft(move.move_id, move.guest_token, draftId);
    setDrafts(current => current && { ...current, finalDraftId: draftId });
    setFinalizeOpen(false);
    openHistoryFromChat();
  }

  useEffect(() => {
    if (!ready) return;
    const frame = requestAnimationFrame(() => {
      const scroll = scrollRef.current;
      if (!scroll) return;
      const target = scroll.querySelector<HTMLElement>('[data-chat-pending]')
        ?? (animatedReplyKey && [...scroll.querySelectorAll<HTMLElement>('[data-reply-key]')].find(node => node.dataset.replyKey === animatedReplyKey))
        ?? scroll.querySelector<HTMLElement>(`[data-chat-step="${step}"]`);
      if (!target) return;
      // 등장 애니메이션(translateY)이 진행 중이면 그만큼 아래에 측정되므로, 끝난 뒤의 위치로 보정한다.
      const transform = getComputedStyle(target).transform;
      const offset = transform && transform !== 'none' ? new DOMMatrixReadOnly(transform).m42 : 0;
      const top = target.getBoundingClientRect().top - offset - scroll.getBoundingClientRect().top + scroll.scrollTop - 8;
      scroll.scrollTo({ top, behavior: hasScrolledRef.current ? 'smooth' : 'instant' });
      hasScrolledRef.current = true;
    });
    return () => cancelAnimationFrame(frame);
  }, [ready, step, pendingText, draft?.chatMessages.length, draft?.notes.length, draft?.conditionAnswers?.length]);

  async function next() {
    updateDraft(current => ({
      ...current,
      answers: current.step >= 1 && current.step <= 3
        ? [...current.answers, { step: current.step, text: questions[current.step - 1].skip }]
        : current.answers,
      chatMessages: current.step >= 1 && current.step <= 3
        ? [...current.chatMessages, { step: current.step, role: 'user', content: questions[current.step - 1].skip }]
        : current.chatMessages,
      choices: [],
      pendingProposal: null,
      step: Math.min(current.step + 1, 4),
    }));
  }

  async function sendChat(text: string) {
    if (!text || !move || !draft || !ready || sending || draft.pendingProposal) return;
    setSending(true);
    setPendingText(text);
    setChatError('');
    try {
      await prepareChat();
      const history = draft.chatMessages.map(({ role, content }) => ({ role, content }));
      const reply = await sendMoveChat(move.move_id, move.guest_token, text, history);
      let savedInventory = reply.inventory ?? null;
      let assistantMessage = reply.message;
      let proposalId = reply.proposal_id;
      let choices = reply.choices;
      let advance = reply.advance;
      if (savedInventory) {
        assistantMessage = '이삿짐 목록에 추가했어요.';
        advance = step <= 3;
      } else if (isAddOnlyProposal(reply)) {
        proposalId = null;
        choices = [];
        if (!hasSizeInMessage(text)) {
          assistantMessage = '추가할 물품의 크기를 알려주세요. 알고 있는 치수를 cm나 mm로 적어주세요.';
          advance = false;
        } else {
          const applied = await applyMoveChat(move.move_id, move.guest_token, reply.proposal_id!);
          savedInventory = applied.inventory;
          assistantMessage = '이삿짐 목록에 추가했어요.';
          advance = step <= 3;
          choices = applied.choices;
        }
      }
      if (savedInventory) setChatInventory(savedInventory);
      setAnimatedReplyKey(`${draft.step}-${draft.chatMessages.filter(entry => entry.step === draft.step).length + 1}`);
      if (advance && !proposalId && step <= 3 && (step > 0 || savedInventory)) setDelayedStep(step + 1);
      updateDraft(current => ({
        ...current,
        chatMessages: [...current.chatMessages, { step: current.step, role: 'user', content: text }, { step: current.step, role: 'assistant', content: assistantMessage, ...(savedInventory ? { inventory: savedInventory } : {}), ...(proposalId ? { proposal: reply.summary } : {}), ...(!advance && !proposalId && !savedInventory ? { followUp: true } : {}) }],
        pendingProposal: proposalId ? { id: proposalId, summary: reply.summary, step: current.step } : null,
        choices,
        answers: advance && current.step >= 1 && current.step <= 3 ? [...current.answers, { step: current.step, text }] : current.answers,
        step: advance && !proposalId && current.step <= 3 && (current.step > 0 || savedInventory)
          ? Math.min(current.step + 1, 4) : current.step,
      }));
      setMessage('');
      setPendingText('');
      if (step === 4) void getMove(move.move_id, move.guest_token).then(setMoveSnapshot).catch(() => {});
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 409) void refreshInventory();
      setChatError(cause instanceof ApiError ? cause.status === 409 ? '목록 상태가 바뀌었어요. 같은 내용을 다시 보내주세요.' : cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : cause.message : '답변을 보내지 못했어요. 다시 시도해주세요.');
    } finally { setPendingText(''); setSending(false); }
  }

  async function applyProposal() {
    if (!move || !draft?.pendingProposal || sending) return;
    setSending(true);
    setPendingText(APPLY_PROPOSAL_TEXT);
    setChatError('');
    try {
      const applied = await applyMoveChat(move.move_id, move.guest_token, draft.pendingProposal.id);
      setAnimatedReplyKey(`${draft.step}-${draft.chatMessages.filter(entry => entry.step === draft.step).length + 1}`);
      if (applied.advance && step >= 1 && step <= 3) setDelayedStep(step + 1);
      setChatInventory(applied.inventory);
      updateDraft(current => ({
        ...current,
        chatMessages: [...current.chatMessages, { step: current.step, role: 'user', content: APPLY_PROPOSAL_TEXT }, { step: current.step, role: 'assistant', content: applied.message }],
        pendingProposal: null,
        choices: applied.choices,
        answers: applied.advance && current.step <= 3 ? [...current.answers, { step: current.step, text: current.chatMessages.filter(entry => entry.step === current.step && entry.role === 'user').at(-1)?.content ?? '' }] : current.answers,
        step: applied.advance && current.step !== 0 && current.step !== 4 ? Math.min(current.step + 1, 5) : current.step,
      }));
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 409) {
        updateDraft(current => ({ ...current, pendingProposal: null }));
        void refreshInventory();
      }
      setChatError(cause instanceof ApiError ? cause.status === 409 ? '목록이 바뀌어 이 제안을 적용할 수 없어요. 내용을 다시 보내주세요.' : cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : cause.message : '변경 내용을 반영하지 못했어요. 다시 시도해주세요.');
    } finally { setPendingText(''); setSending(false); }
  }

  function cancelProposal() {
    const advance = step >= 1 && step <= 3;
    if (advance) setDelayedStep(step + 1);
    updateDraft(current => ({
      ...current,
      chatMessages: [...current.chatMessages, { step: current.step, role: 'user', content: CANCEL_PROPOSAL_TEXT }],
      pendingProposal: null,
      choices: [],
      step: advance ? current.step + 1 : current.step,
    }));
  }

  // 짐싹이 되묻는 중이면 단계 건너뛰기 대신 답변 후보(choices)나 입력창으로 답하게 한다.
  function awaitingAnswer(questionStep: number) {
    if (!draft || draft.step !== questionStep) return false;
    const last = draft.chatMessages.filter(entry => entry.step === questionStep).at(-1);
    if (last?.role !== 'assistant') return false;
    return draft.choices.length > 0 || !!last.followUp;
  }

  // 버튼 대신 채팅으로 답했으면, 짐싹이 답한 뒤 아직 버튼으로 답하지 않은 질문과 버튼 세트를 대화 아래에 다시 보여준다.
  const hasExchange = (questionStep: number) => !!draft?.chatMessages.some(entry => entry.step === questionStep);
  function shouldReask(questionStep: number) {
    if (!draft || draft.step !== questionStep) return false;
    const last = draft.chatMessages.filter(entry => entry.step === questionStep).at(-1);
    // 마지막이 내 말풍선인 경우("반영하지 않을래요.")에도 다시 묻는다.
    return !!last && !draft.pendingProposal && !sending && !awaitingAnswer(questionStep);
  }

  function chatExchange(questionStep: number) {
    if (!draft) return null;
    const messages = draft.chatMessages.filter(entry => entry.step === questionStep);
    const lastAssistantIndex = messages.reduce((last, entry, index) => entry.role === 'assistant' ? index : last, -1);
    return <>
      {messages.map((entry, index) => entry.role === 'user'
        ? <div className="review-user-bubble" key={`${questionStep}-${index}`}>{entry.content}</div>
        : <div className={`review-assistant-reply${animatedReplyKey === `${questionStep}-${index}` ? ' review-assistant-reply--new' : ''}`}
            key={`${questionStep}-${index}`} data-reply-key={`${questionStep}-${index}`}>
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <p className="review-chat-intro">{entry.content}</p>
          {entry.inventory && <InventorySummaryCard inventory={entry.inventory} onOpen={() => navigateReview(routes.inventory)} />}
          {(() => {
            const active = index === lastAssistantIndex && draft.pendingProposal?.step === questionStep;
            const summary = entry.proposal ?? (active ? draft.pendingProposal?.summary : undefined);
            return <>
              {summary && summary.length > 0 && <div className="review-example review-chat-proposal">
                <strong>변경사항</strong>
                {summary.map((item, summaryIndex) => <p key={summaryIndex}>{item}</p>)}
              </div>}
              {active && !sending && <div className="review-chat-proposal-actions">
                <Button onClick={() => void applyProposal()}>이대로 반영하기</Button>
                <Button variant="secondary" onClick={cancelProposal}>취소하기</Button>
              </div>}
            </>;
          })()}
          {index === lastAssistantIndex && draft.step === questionStep && !draft.pendingProposal && draft.choices.length > 0 && <div className="review-chat-choices">
            {draft.choices.map(choice => <button type="button" key={choice} disabled={sending} onClick={() => void sendChat(choice)}>{choice}</button>)}
          </div>}
        </div>)}
      {draft.step === questionStep && pendingText && <>
        <div className="review-user-bubble" data-chat-pending>{pendingText}</div>
        <div className="review-assistant-reply review-assistant-reply--new" role="status">
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <p className="review-chat-intro">답변을 준비하고 있어요.</p>
        </div>
      </>}
    </>;
  }

  function send(event: FormEvent) {
    event.preventDefault();
    const text = message.trim();
    if (step === 4 && condition) {
      const value = condition.field === 'elevator'
        ? /모르|확인 필요/.test(text) ? 'unknown' : /없|안 있/.test(text) ? 'unavailable' : /있/.test(text) ? 'available' : null
        : /안|않|못/.test(text) ? 'not_use' : /사용|이용|쓸게/.test(text) ? 'use' : null;
      if (value) { void answerCondition(value); return; }
    }
    void sendChat(text);
  }

  return <main className="app-page review-chat-page">
    <BrandHeader />
    {ready ? <div className="review-chat-scroll" ref={scrollRef}>
      {error && <p className="review-local-note" role="alert">{error}</p>}
      {analysis?.demo && <p className="review-local-note" role="status">{demoNotice} 예시 결과로는 명세서를 만들 수 없어요.</p>}
      <section className="review-chat-turn" data-chat-step="0">
        <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
        <p className="review-chat-intro">{analysis?.demo ? '서버의 예시 이삿짐을 정리했어요.' : '영상에서 찾은 이삿짐을 정리했어요.'}<br />목록 탭을 눌러 맞는지 확인해주세요.</p>
        <InventorySummaryCard inventory={inventory} onOpen={() => navigateReview(routes.inventory)} />
        {step === 0 && !sending && !hasExchange(0) && <Button disabled={!!draft.pendingProposal} onClick={() => void next()}>확인했어요</Button>}
        {chatExchange(0)}
        {shouldReask(0) && <div className="review-chat-reask">
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <p className="review-chat-intro">목록 탭을 눌러 이삿짐이 맞는지 확인해주세요.</p>
          <InventorySummaryCard inventory={inventory} onOpen={() => navigateReview(routes.inventory)} />
          <Button onClick={() => void next()}>확인했어요</Button>
        </div>}
      </section>
      {step > 0 && !draft.chatMessages.some(entry => entry.step === 0 && entry.inventory) && <div className="review-user-bubble">목록을 확인했어요</div>}
      {questions.slice(0, Math.min(step, 3)).map((question, index) => {
        const questionStep = index + 1;
        const completed = step > questionStep;
        const answer = draft.answers.find(entry => entry.step === questionStep)?.text ?? question.skip;
        return <section className={`review-chat-turn${delayedStep === questionStep ? ' review-chat-turn--delayed' : ''}`} data-chat-step={questionStep} key={questionStep}>
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <h1>{question.title}</h1>
          <p className="review-chat-intro">{question.description}</p>
          <div className="review-example"><strong>예를 들어 이렇게 알려주세요</strong><p>{question.example}</p></div>
          {!completed && !hasExchange(questionStep) && !draft.pendingProposal && !sending && <Button onClick={() => void next()}>{question.skip}</Button>}
          {chatExchange(questionStep)}
          {completed && !draft.chatMessages.some(entry => entry.step === questionStep && entry.role === 'user') && <div className="review-user-bubble">{answer}</div>}
          {shouldReask(questionStep) && <div className="review-chat-reask">
            <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
            <h1>{question.title}</h1>
            <p className="review-chat-intro">{question.description}</p>
            <Button onClick={() => void next()}>{question.skip}</Button>
          </div>}
        </section>;
      })}
      {step === 4 && <section className={`review-chat-turn${delayedStep === 4 ? ' review-chat-turn--delayed' : ''}`} data-chat-step="4">
        {(draft.conditionAnswers ?? []).map((answer, index) => <div className="review-condition-answer" key={`condition-answer-${index}`}>
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <p className="review-chat-intro">{answer.side === 'origin' ? '출발지' : '도착지'}에 {answer.field === 'elevator' ? '엘리베이터가 있나요?' : '사다리차를 이용할까요?'}</p>
          <div className="review-user-bubble">
            {answer.field === 'elevator' ? answer.value === 'available' ? '엘리베이터가 있어요.' : answer.value === 'unavailable' ? '엘리베이터가 없어요.' : '아직 모르겠어요.' : answer.value === 'use' ? '사다리차를 사용할게요.' : '사다리차를 사용하지 않을게요.'}
          </div>
        </div>)}
        {(() => {
          // 채팅을 주고받은 뒤에는 위의 질문에서 버튼을 빼고, 대화 아래에서 같은 질문을 다시 묻는다.
          const step4Messages = draft.chatMessages.filter(entry => entry.step === 4);
          const reask = shouldReask(4);
          // 스크롤 기준점: 조건에 답할 때마다 바뀌는 키로 다음 질문의 프로필을 찾는다.
          const promptKey = `condition-prompt-${draft.conditionAnswers?.length ?? 0}`;
          const prompt = (actions: boolean) => condition ? <>
            <div className="review-avatar" data-reply-key={actions ? promptKey : undefined}><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
            <h1>{condition.side === 'origin' ? '출발지' : '도착지'}에 {condition.field === 'elevator' ? '엘리베이터가 있나요?' : '사다리차를 이용할까요?'}</h1>
            <p className="review-chat-intro">{condition.field === 'elevator' ? '건물 정보를 확인하지 못했어요. 실제 승강기 유무를 알려주세요.' : '이사할 때 사다리차를 이용할지 알려주세요.'}</p>
            {actions && <div className="review-chat-choices">
              {(condition.field === 'elevator'
                ? [['available', '엘리베이터 있어요'], ['unavailable', '엘리베이터 없어요'], ['unknown', '아직 모르겠어요']]
                : [['use', '사다리차 사용할게요'], ['not_use', '사다리차 사용 안 할게요']]
              ).map(([value, label]) => <button type="button" key={value} disabled={conditionBusy} onClick={() => void answerCondition(value)}>{label}</button>)}
            </div>}
          </> : <>
            <div className="review-avatar" data-reply-key={actions ? promptKey : undefined}><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
            <h1>이 내용으로 견적을 비교할까요?</h1>
            <p className="review-chat-intro">확인한 이삿짐과 이사 조건을 바탕으로 이사 유형별 예상 비용을 비교해요. 실제 견적은 업체와 상담할 때 확인해주세요.</p>
            {actions && <Button disabled={sending || !!draft.pendingProposal || !moveSnapshot || !!conditionError} onClick={() => { void confirmList().then(saved => { if (saved) updateDraft(current => ({ ...current, step: 5 })); }); }}>예상 비용 비교하기</Button>}
          </>;
          return <>
            {prompt(step4Messages.length === 0)}
            {conditionError && <p className="review-local-note" role="alert">{conditionError} <button type="button" onClick={() => { if (move) void getMove(move.move_id, move.guest_token).then(setMoveSnapshot).then(() => setConditionError('')).catch(() => setConditionError('이사 조건을 불러오지 못했어요. 다시 시도해주세요.')); }}>다시 시도하기</button></p>}
            {chatExchange(4)}
            {reask && <div className="review-chat-reask">{prompt(true)}</div>}
          </>;
        })()}
      </section>}
      {step >= 5 && <section className="review-chat-turn review-estimate-turn" data-chat-step="5">
        <EstimateConversation total={total} estimateKey={estimateKey} selected={draft.selectedMoveType} pdfEnabled={canDownload} onSelect={type => updateDraft(current => ({ ...current, selectedMoveType: type }))} onPdf={onPdf} />
        {chatExchange(5)}
        {shouldReask(5) && <div className="review-chat-reask">
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <h1>이사 유형별 예상 비용</h1>
          <p className="review-chat-intro">위에서 이사 유형을 고른 뒤 명세서를 받아 여러 업체에 전달하고 실제 금액을 문의하세요.</p>
          <Button aria-disabled={!canDownload} onClick={onPdf}>이삿짐 명세서 PDF 받기</Button>
        </div>}
      </section>}
      {step >= 5 && draft.notes.filter(note => note.step === 5).map((note, index) => <div className="review-user-bubble" key={index}>{note.text}</div>)}
      {step >= 6 && <section className={`review-chat-turn review-document-turn${delayedStep === 6 ? ' review-chat-turn--delayed' : ''}`} data-chat-step="6">
        <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
        <h1>이삿짐 명세서를 받았어요</h1>
        <p className="review-chat-intro">이 명세서를 바탕으로 이사업체의 제안을 비교해볼까요?</p>
        {step === 6 && !hasExchange(6) && <Button disabled={offerBusy || (offerRequest !== null && (offerRequest.status === 'pending' || offerRequest.status === 'partial'))} onClick={() => void onRequestOffers()}>{offerBusy ? '요청 중...' : offerRequest && (offerRequest.status === 'pending' || offerRequest.status === 'partial') ? '업체 제안을 기다리고 있어요' : offerRequest ? '업체 제안 다시 요청하기' : '업체 제안 받아보기'}</Button>}
        {step === 6 && offerRequest && (offerRequest.status === 'expired' || offerRequest.status === 'completed') && !offerRequest.offers.length && <p className="review-local-note" role="status">{offerRequest.error ?? '아직 도착한 업체 제안이 없어요. 다시 요청할 수 있어요.'}</p>}
        {step >= 6 && offerError && <p className="review-local-note" role="alert">{offerError} <button type="button" onClick={() => { setOfferError(''); setOfferRetry(value => value + 1); }}>다시 확인하기</button></p>}
        {step >= 7 && <div className="review-user-bubble">업체 제안을 받아볼래요.</div>}
        {chatExchange(6)}
        {shouldReask(6) && <div className="review-chat-reask">
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <h1>이삿짐 명세서를 받았어요</h1>
          <p className="review-chat-intro">이 명세서를 바탕으로 이사업체의 제안을 비교해볼까요?</p>
          <Button disabled={offerBusy || (offerRequest !== null && (offerRequest.status === 'pending' || offerRequest.status === 'partial'))} onClick={() => void onRequestOffers()}>{offerBusy ? '요청 중...' : offerRequest && (offerRequest.status === 'pending' || offerRequest.status === 'partial') ? '업체 제안을 기다리고 있어요' : offerRequest ? '업체 제안 다시 요청하기' : '업체 제안 받아보기'}</Button>
        </div>}
      </section>}
      {step >= 7 && offerRequest && <section className={`review-chat-turn review-offer-turn${delayedStep === 7 ? ' review-chat-turn--delayed' : ''}`} data-chat-step="7">
        <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
        <h1>이사업체의 제안이 도착했어요.</h1>
        <p className="review-chat-intro">업체별 견적과 조건을 비교하고,<br />계약서 초안을 발급할 업체를 선택해 주세요.</p>
        <div className="review-offer-card"><strong>업체 목록</strong>
          {offerRequest.demo && <p className="review-local-note" role="status">아래 제안은 기능 확인을 위한 시연용 예시예요. 실제 업체 견적이 아닙니다.</p>}
          {offerRequest.offers.map((offer: VendorOffer) => {
            const chosen = finalContract ? finalContract.offer_id === offer.offer_id : draft.selectedOfferId === offer.offer_id;
            const received = drafts?.drafts.some(item => item.offer_id === offer.offer_id);
            return <button type="button" key={offer.offer_id} disabled={!!finalContract || offer.status !== 'submitted' || offer.stale} className={`review-offer-option${chosen ? ' selected' : ''}`} aria-pressed={chosen} onClick={() => updateDraft(current => ({ ...current, selectedOfferId: offer.offer_id }))}>
            <span><strong>{offer.vendor.name}</strong><b>{offer.amount.toLocaleString('ko-KR')}원</b></span>
            <small>{offer.demo ? '시연용 제안 · ' : ''}{offer.status === 'withdrawn' ? '철회된 제안' : offer.status === 'expired' ? '유효 기한 종료' : offer.stale ? '목록 변경으로 재요청 필요' : offer.amount_type === 'estimate' ? '제안 금액 · 최종 금액 확정 전' : '확정 제안 금액'}{finalContract?.offer_id === offer.offer_id ? ' · 최종 선택' : received ? ' · 초안 받음' : ''}</small>
            <span className="review-offer-details">
              <strong>이사 유형</strong><span>{offer.move_type === 'general' ? '일반 이사' : offer.move_type === 'semi_pack' ? '반포장 이사' : '포장 이사'}</span>
              <strong>포함 작업</strong><span>{offer.included_work.join(' · ') || '확인 필요'}</span>
              <strong>직접 할 일</strong><span>{offer.customer_work.join(' · ') || '확인 필요'}</span>
              <strong>추가 확인</strong><span>{offer.extra_checks.join(' · ') || '없음'}</span>
            </span>
          </button>;
          })}
          <p>추후 분쟁에 대비할 수 있도록, 업체와 합의할 내용을 계약서 초안으로 정리해 보세요.</p>
        </div>
        {finalContract && <p className="review-local-note" role="status">{withRo(finalContract.vendor_name)} 이사하기로 확정했어요. 확정한 업체는 바꿀 수 없어요.</p>}
        {draftsError && <p className="review-local-note" role="alert">{draftsError} <button type="button" onClick={() => { setDraftsError(''); setDraftsRetry(value => value + 1); }}>다시 확인하기</button></p>}
        <Button disabled={contractBusy} aria-disabled={!finalContract && !offerRequest.offers.some(offer => offer.offer_id === draft.selectedOfferId && offer.status === 'submitted' && !offer.stale)} onClick={() => void onContractPdf()}>{contractBusy ? '계약서 초안 준비 중...' : finalContract ? '확정한 업체의 계약서 초안 받기' : '선택한 업체로 계약서 초안 받기'}</Button>
        {!finalContract && !offerRequest.offers.some(offer => offer.status === 'submitted' && !offer.stale) && <Button variant="secondary" disabled={offerBusy} onClick={() => void onRequestOffers()}>업체 제안 다시 요청하기</Button>}
        <button className="review-text-button" type="button" onClick={onCompleteMove}>나의 이사 기록에서 이사 완료하기<LinkArrow /></button>
        {chatExchange(7)}
        {shouldReask(7) && <div className="review-chat-reask">
          <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>
          <h1>이사업체의 제안이 도착했어요.</h1>
          <p className="review-chat-intro">업체별 견적과 조건을 비교하고,<br />계약서 초안을 발급할 업체를 선택해 주세요.</p>
          <Button disabled={contractBusy} aria-disabled={!finalContract && !offerRequest.offers.some(offer => offer.offer_id === draft.selectedOfferId && offer.status === 'submitted' && !offer.stale)} onClick={() => void onContractPdf()}>{contractBusy ? '계약서 초안 준비 중...' : finalContract ? '확정한 업체의 계약서 초안 받기' : '선택한 업체로 계약서 초안 받기'}</Button>
          <button className="review-text-button" type="button" onClick={onCompleteMove}>나의 이사 기록에서 이사 완료하기<LinkArrow /></button>
        </div>}
      </section>}
    </div> : <ReviewGate loading={loading} error={error} hasMove={!!move} completed={analysis?.status === 'completed'} onRetry={retry} />}
    <div className="review-chat-bottom">
      <ChatFooter canDownload={canDownload} onPdf={onPdf} result={step >= 5} onContract={() => void onContractPdf()} contractReady={step >= 7 && (!!finalContract || !!offerRequest?.offers.some(offer => offer.offer_id === draft?.selectedOfferId && offer.status === 'submitted' && !offer.stale))} />
      {chatError && <p className="review-local-note" role="alert">{chatError} {chatError.includes('만료') && <button type="button" onClick={() => navigate(routes.login)}>로그인하기</button>}</p>}
      <form className="review-chat-input" onSubmit={send}>
        <input value={message} maxLength={1000} onChange={event => setMessage(event.target.value)} placeholder="수정할 내용을 알려주세요" aria-label="검토 내용" disabled={!ready || sending || !!draft?.pendingProposal} />
        <button type="submit" aria-label="내용 보내기" disabled={!message.trim() || !ready || sending || !!draft?.pendingProposal}><img src={sendIcon} alt="" /></button>
      </form>
      <p>문서는 목록과 이사 조건을 확인한 뒤 만들 수 있어요</p>
    </div>
    {pdfNotice !== null && <PdfNotice guest={!!move?.guest_token} notice={pdfNotice} onClose={() => setPdfNotice(null)} />}
    {contractNotice !== null && <ContractNotice notice={contractNotice} onClose={() => setContractNotice(null)} />}
    {switchConfirm && <ConfirmDialog
      title="새 계약서 초안을 만들까요?"
      message={`${withRo(switchConfirm.from)} 받은 초안이 있어요. ${withRo(switchConfirm.to.vendor.name)} 새 초안을 만들까요? 이전 초안은 그대로 남아요.`}
      confirm="새 초안 만들기"
      onConfirm={() => { setSwitchConfirm(null); void onContractPdf(true); }}
      onClose={() => setSwitchConfirm(null)} />}
    {finalizeOpen && drafts && <FinalizeDialog candidates={latestDraftPerOffer(drafts)} onFinalize={onFinalize} onLater={() => { setFinalizeOpen(false); openHistoryFromChat(); }} onClose={() => setFinalizeOpen(false)} />}
  </main>;
}

export function InventoryPage() {
  const { move, analysis, draft, loading, error, items, added, total, changeQuantity, removeItem, retry } = useReview();
  const [expanded, setExpanded] = useState<string | null>(null);
  const [openedItems, setOpenedItems] = useState<Set<string>>(() => new Set());
  // 수량 조절(Numeric spinner)을 뺀 행 어디를 눌러도 상세를 여닫는다.
  const toggleItem = (itemId: string) => {
    setOpenedItems(current => current.has(itemId) ? current : new Set(current).add(itemId));
    setExpanded(current => current === itemId ? null : itemId);
  };
  const [pendingDelete, setPendingDelete] = useState<{ id: string; label: string; added: boolean } | null>(null);
  // 이사 후 화면에서 연 이사 전 확정 목록은 보기만 한다(수량을 바꾸면 확정이 풀린다).
  const [readOnly] = useState(() => !!window.history.state?.inventoryReadOnly);
  const ready = analysis?.status === 'completed' && !!draft;
  const visibleItems = items.filter(item => item.quantity > 0);

  function decrease(id: string, label: string, quantity: number, isAdded: boolean) {
    if (quantity === 1) {
      setPendingDelete({ id, label, added: isAdded });
      return;
    }
    if (!isAdded) void changeQuantity(id, quantity - 1);
  }

  function confirmDelete() {
    if (!pendingDelete) return;
    if (!pendingDelete.added) void removeItem(pendingDelete.id);
    setExpanded(current => current === pendingDelete.id ? null : current);
    setPendingDelete(null);
  }

  return <main className="app-page review-inventory-page">
    <header className="sub-header"><strong>이삿짐 목록</strong><button type="button" onClick={closeInventory} aria-label="목록 닫기"><img src={inventoryCloseIcon} alt="" /></button></header>
    {ready ? <div className="review-inventory-body">
      {error && <p className="review-local-note" role="alert">{error}</p>}
      <div className="review-inventory-heading"><h1>이삿짐 목록</h1><span>{readOnly ? '확정' : '검토중'}</span></div>
      <p>{analysis?.demo ? '서버에서 제공한 예시 목록이에요.' : '영상 분석을 바탕으로 작성한 목록이에요.'}<br />{analysis?.demo ? '실제 영상 속 물품과 다를 수 있어요.' : '확인한 내용은 명세서에 반영돼요.'}</p>
      {analysis?.demo && <p className="review-local-note" role="status">예시 결과로는 명세서를 만들 수 없어요.</p>}
      <div className="review-inventory-stats"><span>품목 수 <strong>{visibleItems.length + added.filter(item => item.quantity > 0).length}종</strong></span><span>총 수량 <strong>{total}개</strong></span></div>
      <div className="review-inventory-table"><div className="review-inventory-table-head"><span>번호</span><span>품목</span><span>수량</span><span>예상 크기 (cm)</span></div>
        {visibleItems.map((item, index) => <div className="review-inventory-item" key={item.item_id}>
          <div className="review-inventory-row is-toggle" onClick={() => toggleItem(item.item_id)}><small>{String(index + 1).padStart(2, '0')}</small><strong>{item.label_ko}</strong><div className="review-quantity" onClick={event => event.stopPropagation()}><button type="button" disabled={readOnly} onClick={() => decrease(item.item_id, item.label_ko, item.quantity, false)} aria-label={`${item.label_ko} 수량 줄이기`}><img src={inventoryMinusIcon} alt="" /></button><b>{pendingDelete?.id === item.item_id ? 0 : item.quantity}</b><button type="button" disabled={readOnly} onClick={() => void changeQuantity(item.item_id, item.quantity + 1)} aria-label={`${item.label_ko} 수량 늘리기`}><img src={inventoryPlusIcon} alt="" /></button></div><span>{inventorySize(item)}</span><button className={`review-expand${expanded === item.item_id ? ' is-open' : ''}`} type="button" onClick={event => { event.stopPropagation(); toggleItem(item.item_id); }} aria-label={`${item.label_ko} 상세 ${expanded === item.item_id ? '닫기' : '보기'}`} aria-expanded={expanded === item.item_id} aria-controls={`inventory-detail-${item.item_id}`}><img src={inventoryChevronDown} alt="" /></button></div>
          <div id={`inventory-detail-${item.item_id}`} className={`review-inventory-collapsible${expanded === item.item_id ? ' is-open' : ''}`} aria-hidden={expanded !== item.item_id}>
            <div className="review-inventory-collapsible-inner"><div className="review-inventory-detail"><AnalysisPhoto path={item.snapshots[0]?.image_url ?? null} active={openedItems.has(item.item_id)} label={item.label_ko} guestToken={move?.guest_token ?? ''} /><dl><dt>크기</dt><dd>{inventorySize(item)}</dd><dt>분리 여부</dt><dd>{item.disassembly_required == null ? '확인 필요' : item.disassembly_required ? '분리 필요' : '분리 불필요'}</dd><dt>검토</dt><dd>{item.needs_review ? item.review_reasons.join(' · ') || '확인 필요' : '확인 완료'}</dd></dl></div></div>
          </div>
        </div>)}
      </div>
      <div className="review-inventory-total"><strong>합계</strong><strong>{total}개</strong></div>
      <div className="review-inventory-help"><strong>확인해 주세요</strong><p>• 크기는 가로 × 깊이 × 높이 순서의 추정값이에요.<br />• 무게와 분리 여부는 실제 물품 확인이 필요해요.{!readOnly && <><br />• 누락된 물품이나 두고 갈 물품은 채팅으로 알려주세요.</>}</p>{readOnly ? <small>이사 전에 확정한 목록이에요. 이사 후에는 수정할 수 없어요.</small> : <small>수정한 목록은 이사 기록에 저장돼요.</small>}</div>
    </div> : <ReviewGate loading={loading} error={error} hasMove={!!move} completed={analysis?.status === 'completed'} onRetry={retry} />}
    {pendingDelete && <InventoryDeleteDialog label={pendingDelete.label} onCancel={() => setPendingDelete(null)} onConfirm={confirmDelete} />}
  </main>;
}

export function ResultPage() {
  const { move, analysis, inventory, draft, loading, error, total, items, added, estimateKey, updateDraft, confirmList, retry } = useReview();
  const [pdfNotice, setPdfNotice] = useState<PdfNoticeState | null>(null);
  const [contractNotice, setContractNotice] = useState<PdfNoticeState | null>(null);
  const ready = analysis?.status === 'completed' && !!draft;
  const canDownload = ready && !analysis?.demo && inventory?.status === 'confirmed' && total > 0 && !!draft.selectedMoveType;
  // 채팅에서 편집 상태로 남은 목록은 반영 대기 중인 변경안이 없으면 다시 확정해 예상 비용을 계산한다.
  useEffect(() => {
    if (!ready || (draft?.step ?? 0) < 5 || draft?.pendingProposal || inventory?.status !== 'draft') return;
    void confirmList();
  }, [ready, draft?.step, draft?.pendingProposal, inventory?.status]);
  async function onPdf() {
    if (!move || !draft || !canDownload) {
      setPdfNotice({ kind: 'unavailable', message: pdfUnavailableReason(ready, !!analysis?.demo, inventory, total, draft?.selectedMoveType, true) });
      return;
    }
    try {
      await downloadReviewPdf({ moveId: move.move_id, guestToken: move.guest_token, draft, items, added });
      setPdfNotice({ kind: 'success' });
      updateDraft(current => ({ ...current, pdfDownloaded: true, step: Math.max(current.step, 6) }));
    } catch (cause) { setPdfNotice({ kind: 'error', message: cause instanceof Error ? cause.message : '잠시 후 다시 시도해주세요.' }); }
  }
  return <main className="app-page review-result-page"><BrandHeader />
    {ready ? <div className="review-result-body">
      {analysis?.demo && <p className="review-local-note" role="status">{demoNotice} 예시 결과로는 명세서를 만들 수 없어요.</p>}
      <EstimateConversation total={total} estimateKey={estimateKey} selected={draft.selectedMoveType} pdfEnabled={canDownload} onSelect={type => updateDraft(current => ({ ...current, selectedMoveType: type }))} onPdf={onPdf} />
    </div> : <ReviewGate loading={loading} error={error} hasMove={!!move} completed={analysis?.status === 'completed'} onRetry={retry} />}
    <div className="review-chat-bottom review-result-bottom">
      <ChatFooter canDownload={canDownload} onPdf={onPdf} result onContract={() => setContractNotice({ kind: 'unavailable', message: '명세서를 받은 뒤 채팅에서 업체 제안을 선택하면 계약서 초안을 받을 수 있어요.' })} />
      <div className="review-chat-input"><span>수정할 내용을 알려주세요</span><button type="button" onClick={() => navigateReview(routes.chat)} aria-label="채팅으로 돌아가기"><img src={sendIcon} alt="" /></button></div>
      <p>문서는 목록과 이사 조건을 확인한 뒤 만들 수 있어요</p>
    </div>
    {pdfNotice !== null && <PdfNotice guest={!!move?.guest_token} notice={pdfNotice} onClose={() => setPdfNotice(null)} />}
    {contractNotice !== null && <ContractNotice notice={contractNotice} onClose={() => setContractNotice(null)} />}
  </main>;
}
