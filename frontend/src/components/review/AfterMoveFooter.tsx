import { useEffect, useState } from 'react';
import { getContractDraft, listContractDrafts } from '../../api/offers';
import { openBeforeList } from '../../app/routes';
import { draftErrorMessage, finalDraft, toDraftState, type DraftState } from '../../features/contractDrafts';
import { downloadContractPdf } from '../../features/contractPdf';
import { useReview } from '../../features/review';
import { downloadReviewPdf } from '../../features/reviewPdf';
import type { ReviewDraft } from '../../features/review';
import { ChatFooter, ContractNotice, PdfNotice, type PdfNoticeState } from '../../pages/ReviewPages';

/**
 * 이사 후 화면(이사 기록 상세, SC-16 채팅)의 하단 버튼 세 개. 이사 전 채팅과 같은 모양으로,
 * 목록 버튼은 이사 전에 확정한 목록을 읽기 전용으로 연다.
 */
export function AfterMoveFooter({ drafts: givenDrafts }: { drafts?: DraftState | null }) {
  const review = useReview();
  const move = review.move;
  // 이사 기록 상세처럼 부모가 이미 초안 목록을 불러왔으면 그것을 쓰고 다시 요청하지 않는다.
  const external = givenDrafts !== undefined;
  const [ownDrafts, setDrafts] = useState<DraftState | null>(null);
  const drafts = external ? givenDrafts : ownDrafts;
  const [pdfNotice, setPdfNotice] = useState<PdfNoticeState | null>(null);
  const [contractNotice, setContractNotice] = useState<PdfNoticeState | null>(null);
  const [contractBusy, setContractBusy] = useState(false);

  useEffect(() => {
    if (!move || external) return;
    let active = true;
    // 실패해도 버튼은 비활성으로 두고, 누르면 이유를 알려준다.
    listContractDrafts(move.move_id, move.guest_token).then(list => { if (active) setDrafts(toDraftState(list)); }).catch(() => { if (active) setDrafts(null); });
    return () => { active = false; };
  }, [move, external]);
  const finalContract = finalDraft(drafts);

  // 이사 유형은 이사 전 채팅을 한 탭(sessionStorage)에만 저장된다. 새 탭·다른 기기에서 연 이사 기록에는 없으므로,
  // 최종 업체를 정했다면 그 계약서 초안의 이사 유형을 대신 쓴다. 그것도 없으면 PDF에 '확인 필요'로 적는다.
  const [contractMoveType, setContractMoveType] = useState<ReviewDraft['selectedMoveType']>(null);
  const finalDraftId = finalContract?.draft_id;
  useEffect(() => {
    if (!move || !finalDraftId || review.draft?.selectedMoveType) return;
    let active = true;
    getContractDraft(move.move_id, move.guest_token, finalDraftId)
      .then(contract => { if (active) setContractMoveType(({ general: 'standard', semi_pack: 'semi', full_pack: 'full' } as const)[contract.work.move_type]); })
      .catch(() => { /* 못 받으면 버튼은 비활성으로 두고, 누르면 이유를 알려준다. */ });
    return () => { active = false; };
  }, [move, finalDraftId, review.draft?.selectedMoveType]);
  const moveType = review.draft?.selectedMoveType ?? contractMoveType;

  const canDownload = review.analysis?.status === 'completed' && !review.analysis.demo && review.inventory?.status === 'confirmed' && review.total > 0 && !!review.draft;
  async function onPdf() {
    if (!move || !review.draft || !canDownload) {
      setPdfNotice({ kind: 'unavailable', message: '이사 전에 확정한 목록이 있어야 명세서를 받을 수 있어요.' });
      return;
    }
    try {
      await downloadReviewPdf({ moveId: move.move_id, guestToken: move.guest_token, draft: { ...review.draft, selectedMoveType: moveType }, items: review.items, added: review.added });
      setPdfNotice({ kind: 'success' });
    } catch (cause) { setPdfNotice({ kind: 'error', message: cause instanceof Error ? cause.message : '잠시 후 다시 시도해주세요.' }); }
  }

  async function onContract() {
    if (!move || contractBusy) return;
    if (!finalContract) { setContractNotice({ kind: 'unavailable', message: '이사 전 채팅에서 최종 업체를 정하면 계약서 초안을 받을 수 있어요.' }); return; }
    setContractBusy(true);
    try { await downloadContractPdf(await getContractDraft(move.move_id, move.guest_token, finalContract.draft_id)); }
    catch (cause) { setContractNotice({ kind: 'error', message: draftErrorMessage(cause, '계약서 초안을 내려받지 못했어요. 다시 시도해주세요.') }); }
    finally { setContractBusy(false); }
  }

  return <>
    <ChatFooter canDownload={canDownload} onPdf={() => void onPdf()} onInventory={openBeforeList} inventoryLabel="이사 전 확정 목록 보기" onContract={() => void onContract()} contractReady={!!finalContract} />
    {pdfNotice && <PdfNotice guest={!!move?.guest_token} notice={pdfNotice} onClose={() => setPdfNotice(null)} />}
    {contractNotice && <ContractNotice notice={contractNotice} onClose={() => setContractNotice(null)} />}
  </>;
}
