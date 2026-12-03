import { useEffect, useState } from 'react';
import { getContractDraft, listContractDrafts } from '../../api/offers';
import { openBeforeList } from '../../app/routes';
import { draftErrorMessage, finalDraft, toDraftState, type DraftState } from '../../features/contractDrafts';
import { downloadContractPdf } from '../../features/contractPdf';
import { useReview } from '../../features/review';
import { downloadReviewPdf } from '../../features/reviewPdf';
import { ChatFooter, ContractNotice, PdfNotice, type PdfNoticeState } from '../../pages/ReviewPages';

/**
 * 이사 후 화면(이사 기록 상세, SC-16 채팅)의 하단 버튼 세 개. 이사 전 채팅과 같은 모양으로,
 * 목록 버튼은 이사 전에 확정한 목록을 읽기 전용으로 연다.
 */
export function AfterMoveFooter() {
  const review = useReview();
  const move = review.move;
  const [drafts, setDrafts] = useState<DraftState | null>(null);
  const [pdfNotice, setPdfNotice] = useState<PdfNoticeState | null>(null);
  const [contractNotice, setContractNotice] = useState<PdfNoticeState | null>(null);
  const [contractBusy, setContractBusy] = useState(false);

  useEffect(() => {
    if (!move) return;
    let active = true;
    // 실패해도 버튼은 비활성으로 두고, 누르면 이유를 알려준다.
    listContractDrafts(move.move_id, move.guest_token).then(list => { if (active) setDrafts(toDraftState(list)); }).catch(() => { if (active) setDrafts(null); });
    return () => { active = false; };
  }, [move]);
  const finalContract = finalDraft(drafts);

  const canDownload = review.analysis?.status === 'completed' && !review.analysis.demo && review.inventory?.status === 'confirmed' && review.total > 0 && !!review.draft?.selectedMoveType;
  async function onPdf() {
    if (!move || !review.draft || !canDownload) {
      setPdfNotice({ kind: 'unavailable', message: '이사 전에 확정한 목록과 이사 유형이 있어야 명세서를 받을 수 있어요. 이사 준비를 했던 기기에서 다시 시도해주세요.' });
      return;
    }
    try {
      await downloadReviewPdf({ moveId: move.move_id, guestToken: move.guest_token, draft: review.draft, items: review.items, added: review.added });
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
