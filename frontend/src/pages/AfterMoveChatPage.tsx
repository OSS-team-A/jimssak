import { useEffect, useRef, useState, type FormEvent } from 'react';
import { BrandHeader } from '../components/common/BrandHeader';
import { Button } from '../components/common/Button';
import { ApiError } from '../api/client';
import { checkComparisonItem, completeComparison, getComparison, sendComparisonChat, type Comparison } from '../api/comparison';
import { navigate, openAfterAnalysis, openAfterListFromChat, routes } from '../app/routes';
import { afterIntro, checkLabel, concernItems, loadAfterChat, saveAfterChat, type AfterChatState } from '../features/afterChat';
import { useReview } from '../features/review';
import { downloadReviewPdf } from '../features/reviewPdf';
import { PdfNotice, type PdfNoticeState } from './ReviewPages';
import chatAvatar from '../assets/chat-avatar.svg';
import listIcon from '../assets/chat-list.svg';
import sendIcon from '../assets/chat-send.svg';
import downloadIcon from '../assets/chat-download.svg';
import activeDownloadIcon from '../assets/chat-download-active.svg';
import chevronIcon from '../assets/chat-chevron.svg';
import rowChevronIcon from '../assets/chat-row-chevron.svg';

const LIST_CHECKED_TEXT = '목록을 확인했어요';
const APPLY_TEXT = '이대로 반영해주세요.';
const CANCEL_TEXT = '반영하지 않을래요.';

const Avatar = () => <div className="review-avatar"><img src={chatAvatar} alt="" /><strong>짐싹</strong></div>;

function errorText(cause: unknown, fallback: string) {
  if (cause instanceof ApiError && cause.status === 401) return '로그인이 만료됐어요. 다시 로그인해주세요.';
  if (cause instanceof ApiError && cause.status === 409) return '비교 결과가 바뀌었거나 이미 검토를 마쳤어요. 다시 불러와 주세요.';
  return fallback;
}

/** SC-16 · 의심 · 미확인 항목 검토. 이사 후 비교 결과를 채팅으로 안내하고 확인 답을 저장한다. */
export function AfterMoveChatPage() {
  const review = useReview();
  const move = review.move;
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [chat, setChat] = useState<AfterChatState | null>(null);
  const [loadError, setLoadError] = useState('');
  const [retryKey, setRetryKey] = useState(0);
  const [message, setMessage] = useState('');
  const [pendingText, setPendingText] = useState('');
  const [busy, setBusy] = useState(false);
  const [chatError, setChatError] = useState('');
  const [pdfNotice, setPdfNotice] = useState<PdfNoticeState | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!move) return;
    let active = true;
    getComparison(move.move_id, move.guest_token).then(result => {
      if (!active) return;
      // 비교가 끝나지 않았으면 분석 대기·실패 화면(SC-15D·F)에서 기다린다.
      if (result.status !== 'completed' || !result.comparison_id) { openAfterAnalysis(); return; }
      setComparison(result);
      setChat(loadAfterChat(move.move_id, result.comparison_id));
      setLoadError('');
    }).catch(cause => { if (active) setLoadError(errorText(cause, '이사 후 비교 결과를 불러오지 못했어요.')); });
    return () => { active = false; };
  }, [move, retryKey]);

  const messageCount = chat?.messages.length ?? 0;
  useEffect(() => {
    const scroll = scrollRef.current;
    if (scroll) scroll.scrollTo({ top: scroll.scrollHeight, behavior: messageCount ? 'smooth' : 'auto' });
  }, [messageCount, pendingText, chat?.listChecked, comparison?.reviewed_at]);

  function update(change: (current: AfterChatState) => AfterChatState) {
    if (!move) return;
    setChat(current => {
      if (!current) return current;
      const next = change(current);
      saveAfterChat(move.move_id, next);
      return next;
    });
  }

  const reviewed = !!comparison?.reviewed_at;
  const listChecked = !!chat?.listChecked || reviewed;
  const canChat = !!comparison && !reviewed && !busy && !chat?.pending;

  async function send(text: string) {
    if (!move || !comparison?.comparison_id || !chat || !canChat) return;
    setBusy(true);
    setPendingText(text);
    setChatError('');
    try {
      const history = chat.messages.map(({ role, content }) => ({ role, content }));
      const reply = await sendComparisonChat(move.move_id, move.guest_token, comparison.comparison_id, text, history);
      const checks = reply.checks.filter(check => comparison.items.some(item => item.item_id === check.item_id));
      update(current => ({
        ...current,
        messages: [...current.messages, { role: 'user', content: text }, { role: 'assistant', content: reply.message, ...(checks.length ? { checks } : {}) }],
        pending: checks.length ? checks : null,
      }));
    } catch (cause) {
      setChatError(errorText(cause, '답변을 가져오지 못했어요. 다시 시도해주세요.'));
      setMessage(text);
    } finally { setBusy(false); setPendingText(''); }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const text = message.trim();
    if (!text || !canChat) return;
    setMessage('');
    void send(text);
  }

  async function applyChecks() {
    if (!move || !comparison?.comparison_id || !chat?.pending || busy) return;
    setBusy(true);
    setPendingText(APPLY_TEXT);
    setChatError('');
    try {
      let latest = comparison;
      for (const check of chat.pending) latest = await checkComparisonItem(move.move_id, move.guest_token, comparison.comparison_id, check.item_id, check.user_check);
      setComparison(latest);
      update(current => ({ ...current, pending: null, messages: [...current.messages, { role: 'user', content: APPLY_TEXT }, { role: 'assistant', content: '확인한 내용을 목록에 반영했어요. 더 확인한 물품이 있으면 알려주세요.' }] }));
    } catch (cause) {
      setChatError(errorText(cause, '확인 결과를 저장하지 못했어요. 다시 시도해주세요.'));
    } finally { setBusy(false); setPendingText(''); }
  }

  function cancelChecks() {
    update(current => ({ ...current, pending: null, messages: [...current.messages, { role: 'user', content: CANCEL_TEXT }] }));
  }

  async function finish() {
    if (!move || !comparison?.comparison_id || busy) return;
    setBusy(true);
    setChatError('');
    try { setComparison(await completeComparison(move.move_id, move.guest_token, comparison.comparison_id)); }
    catch (cause) { setChatError(errorText(cause, '검토 결과를 저장하지 못했어요. 다시 시도해주세요.')); }
    finally { setBusy(false); }
  }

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

  const items = comparison?.items ?? [];
  const total = items.reduce((sum, item) => sum + item.quantity, 0);
  const open = comparison ? concernItems(comparison) : [];
  const intro = comparison ? afterIntro(comparison) : null;
  const labelOf = (itemId: string) => items.find(item => item.item_id === itemId)?.label_ko ?? '물품';
  const lastIndex = (chat?.messages.length ?? 0) - 1;

  return <main className="app-page review-chat-page after-review-chat">
    <BrandHeader />
    {comparison && chat && intro ? <div className="review-chat-scroll" ref={scrollRef}>
      <section className="review-chat-turn">
        <Avatar />
        <h1>{intro.title}</h1>
        <p className="review-chat-intro">{intro.lines.map((line, index) => <span key={index}>{line}{index < intro.lines.length - 1 && <br />}</span>)}</p>
        <button className="review-summary" type="button" onClick={openAfterListFromChat}>
          <span className="review-summary-title">이삿짐 목록<img src={chevronIcon} alt="" /></span>
          {[...open, ...items.filter(item => !open.includes(item))].slice(0, 5).map(item => <span className="review-summary-row" key={item.item_id}><span>{item.label_ko}</span><strong>{item.quantity}개</strong><img src={rowChevronIcon} alt="" /></span>)}
          {items.length === 0 && <span className="review-summary-empty">비교할 물품이 없어요.</span>}
          <span className={`review-summary-count${open.length ? ' after-concern-count' : ''}`}>총 {total}개 · {open.length ? `확인이 필요한 물품 ${open.length}개` : '누르면 자세히 볼 수 있어요'}</span>
        </button>
        {!listChecked && !chat.messages.length && <Button onClick={() => update(current => ({ ...current, listChecked: true }))}>확인했어요</Button>}
      </section>
      {listChecked && <>
        <div className="review-user-bubble">{LIST_CHECKED_TEXT}</div>
        <section className="review-chat-turn">
          <Avatar />
          <h1>물품은 직접 확인해보셨나요?</h1>
          <p className="review-chat-intro">상태가 달라 보이거나 영상에서 찾지 못한 물품을<br />목록에서 확인해주세요. 직접 확인한 결과가 있다면<br />채팅으로 알려주셔도 돼요.</p>
          <div className="review-example"><strong>예를 들어 이렇게 알려주세요</strong><p>“의자는 괜찮아요. 옷장은 아직 못 찾았어요.”</p></div>
        </section>
      </>}
      {chat.messages.map((entry, index) => entry.role === 'user'
        ? <div className="review-user-bubble" key={index}>{entry.content}</div>
        : <div className="review-assistant-reply" key={index}>
          <Avatar />
          <p className="review-chat-intro">{entry.content}</p>
          {entry.checks && <div className="review-example review-chat-proposal">
            <strong>변경사항</strong>
            {entry.checks.map(check => <p key={check.item_id}>{labelOf(check.item_id)} · {checkLabel(check.user_check)}</p>)}
          </div>}
          {index === lastIndex && chat.pending && !busy && <div className="review-chat-proposal-actions">
            <Button onClick={() => void applyChecks()}>이대로 반영하기</Button>
            <Button variant="secondary" onClick={cancelChecks}>취소하기</Button>
          </div>}
        </div>)}
      {pendingText && <>
        <div className="review-user-bubble">{pendingText}</div>
        <div className="review-assistant-reply" role="status"><Avatar /><p className="review-chat-intro">{pendingText === APPLY_TEXT ? '확인 결과를 저장하고 있어요.' : '답변을 준비하고 있어요.'}</p></div>
      </>}
      {/* 버튼 대신 채팅으로 답했으면, 답변 뒤에 아직 누르지 않은 질문과 버튼 세트를 다시 보여준다. */}
      {!listChecked && !reviewed && chat.messages.length > 0 && !chat.pending && !busy && <div className="review-chat-reask">
        <Avatar />
        <p className="review-chat-intro">목록 탭을 눌러 직접 확인해주세요.</p>
        <Button onClick={() => update(current => ({ ...current, listChecked: true }))}>확인했어요</Button>
      </div>}
      {listChecked && !reviewed && !chat.pending && !busy && (chat.messages.length > 0 ? <div className="review-chat-reask">
        <Avatar />
        <h1>물품은 직접 확인해보셨나요?</h1>
        <p className="review-chat-intro">상태가 달라 보이거나 영상에서 찾지 못한 물품을<br />목록에서 확인해주세요. 직접 확인한 결과가 있다면<br />채팅으로 알려주셔도 돼요.</p>
        <div className="after-chat-save">
          <Button onClick={() => void finish()}>검토 결과 저장하기</Button>
          <p className="review-local-note">확인하지 못한 물품은 확인 필요로 저장돼요</p>
        </div>
      </div> : <div className="after-chat-save">
        <Button onClick={() => void finish()}>검토 결과 저장하기</Button>
        <p className="review-local-note">확인하지 못한 물품은 확인 필요로 저장돼요</p>
      </div>)}
      {reviewed && <section className="review-chat-turn">
        <Avatar />
        <h1>이사 후 물품 확인을 마쳤어요</h1>
        <p className="review-chat-intro">확인한 내용을 이사 기록에 저장했어요.<br />아직 찾지 못한 물품은 ‘확인필요’로 남겨뒀어요.<br />나의 이사 기록에서 결과를 언제든 다시 볼 수 있어요.</p>
        <Button variant="secondary" onClick={() => navigate(routes.home)}>홈으로 돌아가기</Button>
      </section>}
    </div> : <div className="review-gate">
      <p>{!move ? '이사 기록을 찾을 수 없어요. 나의 이사 기록에서 다시 시작해주세요.' : loadError || '이사 후 비교 결과를 불러오고 있어요.'}</p>
      {(!move || loadError) && <Button variant="secondary" onClick={() => !move ? navigate(routes.history) : loadError.includes('만료') ? navigate(routes.login) : setRetryKey(key => key + 1)}>{!move ? '나의 이사 기록으로' : loadError.includes('만료') ? '로그인하기' : '다시 불러오기'}</Button>}
    </div>}
    <div className="review-chat-bottom">
      <div className="review-chat-footer"><div className="review-footer-tabs after-chat-tabs">
        <button type="button" className="review-footer-inventory" onClick={openAfterListFromChat} disabled={!comparison}><img src={listIcon} alt="" />이사전 확정 목록 열기</button>
        <button type="button" className={canDownload ? 'review-pdf-ready' : ''} onClick={() => void onPdf()} aria-disabled={!canDownload}><img src={canDownload ? activeDownloadIcon : downloadIcon} alt="" />이삿짐 명세서 PDF 받기</button>
      </div></div>
      {chatError && <p className="review-local-note" role="alert">{chatError} {chatError.includes('만료') ? <button type="button" onClick={() => navigate(routes.login)}>로그인하기</button> : chatError.includes('다시 불러와') && <button type="button" onClick={() => setRetryKey(key => key + 1)}>다시 불러오기</button>}</p>}
      <form className="review-chat-input" onSubmit={submit}>
        <input value={message} maxLength={1000} onChange={event => setMessage(event.target.value)} placeholder="확인한 내용을 알려주세요" aria-label="확인한 내용" disabled={!canChat} />
        <button type="submit" aria-label="내용 보내기" disabled={!message.trim() || !canChat}><img src={sendIcon} alt="" /></button>
      </form>
      <p>문서는 목록과 이사 조건을 확인한 뒤 만들 수 있어요</p>
    </div>
    {pdfNotice !== null && <PdfNotice guest={!!move?.guest_token} notice={pdfNotice} onClose={() => setPdfNotice(null)} />}
  </main>;
}
