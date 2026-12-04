export const routes = {
  home: '/', guide: '/guide', login: '/login', signup: '/signup', chat: '/chat', capture: '/capture', inventory: '/inventory',
  moveInfo: '/move-info', analysis: '/analysis', result: '/result', history: '/history', historyDetail: '/history/detail',
  afterReview: '/after-review', afterChat: '/after-chat',
} as const;

export type AppRoute = (typeof routes)[keyof typeof routes];

export function navigate(path: AppRoute) {
  window.history.pushState({}, '', path);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

export function openGuide() {
  window.history.pushState({ guideReturnTo: window.location.pathname + window.location.search }, '', routes.guide);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

export function closeGuide() {
  if (window.history.state?.guideReturnTo) window.history.back();
  else navigate(routes.home);
}

/** 로그인 화면을 연다. 로그인하면 연 화면(쿼리·화면 기록 상태 포함)으로 돌아간다. */
export function openLogin() {
  window.history.pushState({ loginReturnTo: window.location.pathname + window.location.search }, '', routes.login);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

/** 로그인·회원가입 뒤 이동. 로그인을 연 화면이 바로 뒤에 있으면 그 화면으로, 회원가입이거나 연 화면을 모르면 홈으로. */
export function finishLogin(isSignup: boolean) {
  const returnTo = window.history.state?.loginReturnTo;
  if (!isSignup && typeof returnTo === 'string') {
    // 앞으로 가기로 로그인 화면이 다시 열리지 않게 로그인 기록을 돌아갈 주소로 바꾼 뒤 되돌아간다.
    window.history.replaceState({}, '', returnTo);
    window.history.back();
    return;
  }
  window.history.replaceState({}, '', routes.home);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

export function openHistoryFromChat() {
  window.history.pushState({ historyReturnTo: routes.chat }, '', routes.history);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

export function closeHistory() {
  if (window.history.state?.historyReturnTo === routes.chat) window.history.back();
  else navigate(routes.home);
}

function pushWithQuery(path: string, state: Record<string, unknown> = {}) {
  window.history.pushState(state, '', path);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

/** 이사 후 촬영(SC-14·15). */
export const openAfterCapture = () => pushWithQuery(`${routes.capture}?mode=after`);
/** 이사 후 분석 대기·완료·실패(SC-15D·E·F). 뒤로가기로 촬영 화면에 돌아가지 않도록 기록을 바꾼다. */
export function openAfterAnalysis() {
  window.history.replaceState({}, '', `${routes.analysis}?mode=after`);
  window.dispatchEvent(new PopStateEvent('popstate'));
}
/** 이사 후 목록(SC-16A·B)을 열 때(SC-16 채팅, 이사 기록 상세). 목록을 닫으면 연 화면으로 돌아온다. */
export const openAfterList = () => pushWithQuery(routes.afterReview, { afterChatReturn: true });
/** 이사 후 화면에서 이사 전에 확정한 목록을 읽기 전용으로 연다. 닫으면 연 화면으로 돌아간다. */
export const openBeforeList = () => pushWithQuery(routes.inventory, { inventoryReturn: true, inventoryReadOnly: true });
/** 이삿짐 목록 닫기. 다른 화면에서 열었으면 그 화면으로, 아니면 이사 전 채팅으로. */
export function closeInventory() {
  if (window.history.state?.inventoryReturn) window.history.back();
  else navigate(routes.chat);
}
export function closeAfterList() {
  if (window.history.state?.afterChatReturn) window.history.back();
  else navigate(routes.history);
}
