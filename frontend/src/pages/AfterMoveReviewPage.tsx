import { useEffect, useState } from 'react';
import { navigate, routes } from '../app/routes';
import { Button } from '../components/common/Button';
import { ApiError } from '../api/client';
import { checkComparisonItem, completeComparison, getComparison, retryComparison, type Comparison } from '../api/comparison';
import { getAnalysisPhoto, getInventory } from '../api/moves';
import { inventorySize, inventoryWeight } from '../features/inventoryMeasurements';
import type { Inventory } from '../types/move';
import downIcon from '../assets/inventory-chevron-down.svg';
import closeIcon from '../assets/inventory-close.svg';
import minusIcon from '../assets/inventory-minus.svg';
import plusIcon from '../assets/inventory-plus.svg';

type MoveSession = { move_id: string; guest_token: string };
function activeMove(): MoveSession | null {
  try {
    const raw = sessionStorage.getItem('jimssak-member-move') || sessionStorage.getItem('jimssak-guest-move');
    return raw ? JSON.parse(raw) as MoveSession : null;
  } catch { return null; }
}

function ComparisonPhoto({ path, label, guestToken }: { path: string | null; label: string; guestToken: string }) {
  const [src, setSrc] = useState('');
  useEffect(() => {
    if (!path) { setSrc(''); return; }
    let active = true;
    let objectUrl = '';
    void getAnalysisPhoto(path, guestToken).then(blob => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setSrc(objectUrl);
    }).catch(() => { if (active) setSrc(''); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [path, guestToken]);
  return <div className="review-inventory-photo">{src && <img src={src} alt={`${label} 분석 사진`} />}</div>;
}

export function AfterMoveReviewPage() {
  const [move] = useState(activeMove);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [loading, setLoading] = useState(!!move);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    if (!move) return;
    let active = true;
    let timer: number | undefined;
    const load = async () => {
      try {
        const [result, listed] = await Promise.all([getComparison(move.move_id, move.guest_token), getInventory(move.move_id, move.guest_token)]);
        if (!active) return;
        setComparison(result);
        setInventory(listed);
        setError('');
        if (result.status === 'queued' || result.status === 'running') timer = window.setTimeout(load, 2500);
      } catch (cause) {
        if (active) setError(cause instanceof ApiError && cause.status === 401 ? '로그인이 만료됐어요. 다시 로그인해주세요.' : '이사 후 목록을 불러오지 못했어요.');
      } finally { if (active) setLoading(false); }
    };
    void load();
    return () => { active = false; window.clearTimeout(timer); };
  }, [move, retryKey]);

  async function saveCheck(itemId: string, answer: 'confirmed' | 'not_found') {
    if (!move || !comparison?.comparison_id || saving) return;
    setSaving(true);
    try { setComparison(await checkComparisonItem(move.move_id, move.guest_token, comparison.comparison_id, itemId, answer)); setError(''); }
    catch (cause) { setError(cause instanceof ApiError && cause.status === 409 ? '비교 결과가 변경됐어요. 다시 불러와 주세요.' : '확인 결과를 저장하지 못했어요. 다시 시도해 주세요.'); }
    finally { setSaving(false); }
  }

  async function finish() {
    if (!move || !comparison?.comparison_id || saving) return;
    setSaving(true);
    try { setComparison(await completeComparison(move.move_id, move.guest_token, comparison.comparison_id)); navigate(routes.history); }
    catch { setError('검토를 마치지 못했어요. 다시 시도해 주세요.'); }
    finally { setSaving(false); }
  }

  async function retry() {
    if (!move || !comparison?.comparison_id || saving) return;
    setSaving(true);
    try { setComparison(await retryComparison(move.move_id, move.guest_token, comparison.comparison_id)); setError(''); setRetryKey(key => key + 1); }
    catch { setError('비교를 다시 시작하지 못했어요. 영상을 확인해 주세요.'); }
    finally { setSaving(false); }
  }

  const items = comparison?.items ?? [];
  const total = items.reduce((sum, item) => sum + item.quantity, 0);
  const notesById = new Map(inventory?.items.map(item => [item.item_id, item.notes] as const) ?? []);
  const ready = comparison?.status === 'completed';
  return <main className="app-page review-inventory-page after-review-list">
    <header className="sub-header"><strong>이삿짐 목록</strong><button type="button" onClick={() => navigate(routes.history)} aria-label="닫기"><img src={closeIcon} alt="" /></button></header>
    {ready ? <div className="review-inventory-body">
      <div className="review-inventory-heading"><h1>이삿짐 목록</h1><span className={comparison.summary.needs_attention ? 'after-badge-concern' : 'after-badge-normal'}>{comparison.summary.needs_attention ? '확인 필요' : '이상 없음'}</span></div>
      <p>이사 전 목록과 이사 후 영상을 비교했어요.<br />확인이 필요한 물품을 직접 확인해 주세요.</p>
      {comparison.demo && <p role="status">서버에서 제공한 예시 비교 결과예요. 실제 영상 결과가 아닐 수 있어요.</p>}
      <div className="review-inventory-stats"><span>품목 수 <strong>{items.length}종</strong></span><span>총 수량 <strong>{total}개</strong></span></div>
      <div className="review-inventory-table"><div className="review-inventory-table-head"><span>번호</span><span>품목</span><span>수량</span><span>예상 크기 (cm)</span></div>
        {items.map((item, index) => {
          const open = expanded === item.item_id;
          const measured = { dimensions_cm: item.dimensions_cm, notes: notesById.get(item.item_id) ?? null };
          const concern = item.needs_check && item.user_check !== 'confirmed';
          return <div className={`review-inventory-item${concern ? ' after-item-concern' : ''}`} key={item.item_id}>
            <div className="review-inventory-row" onClick={() => setExpanded(open ? null : item.item_id)}>
              <small>{String(index + 1).padStart(2, '0')}</small><strong>{item.label_ko}</strong>
              <div className="review-quantity" aria-label={`수량 ${item.quantity}개`}><img src={minusIcon} alt="" /><b>{item.quantity}</b><img src={plusIcon} alt="" /></div>
              <span>{inventorySize(measured)}</span>
              <button className={`review-expand${open ? ' is-open' : ''}`} type="button" onClick={event => { event.stopPropagation(); setExpanded(open ? null : item.item_id); }} aria-label={`${item.label_ko} 상세 ${open ? '닫기' : '보기'}`} aria-expanded={open} aria-controls={`after-item-${item.item_id}`}><img src={downIcon} alt="" /></button>
            </div>
            <div id={`after-item-${item.item_id}`} className={`review-inventory-collapsible${open ? ' is-open' : ''}`} aria-hidden={!open}><div className="review-inventory-collapsible-inner"><div className="after-review-detail">
              <p>{item.result === 'changed' ? '상태 변화가 의심돼요.' : item.result === 'missing' ? '이사 후 영상에서 확인되지 않았어요.' : '이상 없는 물품이에요.'}</p>
              {item.reasons.length > 0 && <p>{item.reasons.join(' · ')}</p>}
              <div className="after-review-photo-stack">
                <ComparisonPhoto path={open ? item.before_photos[0]?.image_url ?? null : null} label={`${item.label_ko} 이사 전`} guestToken={move?.guest_token ?? ''} />
                <ComparisonPhoto path={open ? item.after_photos[0]?.image_url ?? null : null} label={`${item.label_ko} 이사 후`} guestToken={move?.guest_token ?? ''} />
              </div>
              <dl><dt>크기</dt><dd>{inventorySize(measured)}</dd><dt>예상 무게</dt><dd>{inventoryWeight(measured)}</dd><dt>분리 여부</dt><dd>{item.disassembly_possible == null ? '확인 필요' : item.disassembly_possible ? '분리 가능' : '분리 불가'}</dd></dl>
              {item.needs_check && <div className="after-review-confirm"><button type="button" className={item.user_check === 'confirmed' ? 'selected' : ''} disabled={saving || !!comparison.reviewed_at} onClick={() => void saveCheck(item.item_id, 'confirmed')}>✓ 직접 확인했어요</button><button type="button" className={item.user_check === 'not_found' ? 'selected' : ''} disabled={saving || !!comparison.reviewed_at} onClick={() => void saveCheck(item.item_id, 'not_found')}>? 아직 못 찾았어요</button></div>}
            </div></div></div>
          </div>;
        })}
      </div>
      <div className="review-inventory-total"><strong>합계</strong><strong>{total}개</strong></div>
      {items.length === 0 && <p>비교할 물품이 없어요.</p>}
      {error && <p role="alert">{error} <button type="button" onClick={() => setRetryKey(key => key + 1)}>다시 불러오기</button></p>}
      {!comparison.reviewed_at && <Button onClick={() => void finish()} disabled={saving}>확인했어요</Button>}
    </div> : <div className="review-gate"><p>{error || (loading ? '이사 후 목록을 불러오고 있어요.' : comparison?.status === 'failed' ? comparison.error?.message || '이사 후 영상 비교에 실패했어요.' : comparison?.status === 'queued' || comparison?.status === 'running' ? '이사 후 영상을 비교하고 있어요.' : '이사 후 영상 비교 결과가 아직 없어요.')}</p>
      {!loading && <Button variant="secondary" onClick={() => error.includes('만료') ? navigate(routes.login) : comparison?.status === 'failed' && comparison.error?.retryable ? void retry() : setRetryKey(key => key + 1)}>{error.includes('만료') ? '로그인하기' : comparison?.status === 'failed' && comparison.error?.retryable ? '다시 분석하기' : '다시 확인하기'}</Button>}
    </div>}
  </main>;
}
