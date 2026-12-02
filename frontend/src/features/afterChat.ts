import type { Comparison, ComparisonChatReply } from '../api/comparison';

export type AfterCheck = ComparisonChatReply['checks'][number];
export type AfterChatMessage = { role: 'user' | 'assistant'; content: string; checks?: AfterCheck[] };
/** SC-16 채팅 진행 상태. 비교(comparison_id)가 바뀌면 처음부터 다시 시작한다. */
export type AfterChatState = { comparisonId: string; listChecked: boolean; messages: AfterChatMessage[]; pending: AfterCheck[] | null };

const key = (moveId: string) => `jimssak-after-chat-${moveId}`;
const empty = (comparisonId: string): AfterChatState => ({ comparisonId, listChecked: false, messages: [], pending: null });

export function loadAfterChat(moveId: string, comparisonId: string): AfterChatState {
  try {
    const saved = JSON.parse(sessionStorage.getItem(key(moveId)) ?? 'null') as AfterChatState | null;
    if (saved?.comparisonId === comparisonId) return { ...empty(comparisonId), ...saved };
  } catch { /* 손상된 브라우저 저장값은 버린다. */ }
  return empty(comparisonId);
}

export function saveAfterChat(moveId: string, state: AfterChatState) {
  try { sessionStorage.setItem(key(moveId), JSON.stringify(state)); } catch { /* 저장이 막혀도 화면은 계속 쓸 수 있다. */ }
}

/** 이사 후 목록(SC-16A·B)에서 "확인했어요"를 누르면 채팅의 목록 확인 단계를 마친 것으로 기록한다. */
export function markAfterListChecked(moveId: string, comparisonId: string) {
  saveAfterChat(moveId, { ...loadAfterChat(moveId, comparisonId), listChecked: true });
}

/** 아직 사용자가 직접 확인하지 않은, 확인이 필요한 물품. */
export const concernItems = (comparison: Comparison) =>
  comparison.items.filter(item => item.needs_check && item.user_check !== 'confirmed');

/** SC-16 첫 안내 문구. 상태 변화 의심과 찾지 못한 물품 수에 맞춰 문장을 만든다. */
export function afterIntro(comparison: Comparison) {
  const open = concernItems(comparison);
  const changed = open.filter(item => item.result === 'changed').length;
  const missing = open.filter(item => item.result === 'missing').length;
  if (!changed && !missing) return { title: '확인이 필요한 물품이 없어요', lines: ['이사 전후 영상을 비교했어요.', '이사 전 목록의 물품을 이사 후 영상에서 모두 찾았어요.', '목록 탭을 눌러 결과를 확인해주세요.'] };
  const found = changed && missing
    ? [`상태가 달라 보이는 물품 ${changed}개와`, `이사 후 영상에서 찾지 못한 물품 ${missing}개가 있어요.`]
    : changed ? [`상태가 달라 보이는 물품 ${changed}개가 있어요.`] : [`이사 후 영상에서 찾지 못한 물품 ${missing}개가 있어요.`];
  return { title: '확인이 필요한 물품이 있어요', lines: ['이사 전후 영상을 비교했어요.', ...found, '목록 탭을 눌러 직접 확인해주세요.'] };
}

export const checkLabel = (check: AfterCheck['user_check']) => check === 'confirmed' ? '직접 확인했어요' : '아직 못 찾았어요';
