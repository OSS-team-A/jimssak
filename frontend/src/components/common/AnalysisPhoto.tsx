import { useEffect, useState } from 'react';
import { getAnalysisPhoto } from '../../api/moves';

type PhotoState = { path: string; status: 'ready'; src: string } | { path: string; status: 'failed' };

/**
 * 이삿짐 분석 사진. 불러오는 동안은 스켈레톤, 사진이 없거나 실패하면 안내를 보여준다.
 * active가 false(접힌 상태)면 요청하지 않고 스켈레톤만 둔다.
 */
export function AnalysisPhoto({ path, label, guestToken, active: visible = true }: { path: string | null; label: string; guestToken: string; active?: boolean }) {
  const [photo, setPhoto] = useState<PhotoState | null>(null);
  useEffect(() => {
    if (!path || !visible) return;
    let active = true;
    let objectUrl = '';
    void getAnalysisPhoto(path, guestToken).then(blob => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setPhoto({ path, status: 'ready', src: objectUrl });
    }).catch(() => { if (active) setPhoto({ path, status: 'failed' }); });
    // 접거나 경로가 바뀌면 해제한 주소를 다시 쓰지 않도록 상태도 비운다.
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); setPhoto(null); };
  }, [path, guestToken, visible]);

  const current = photo?.path === path ? photo : null;
  const status = !visible ? 'loading' : !path ? 'failed' : current?.status ?? 'loading';
  if (status === 'loading') return <div className="review-inventory-photo review-inventory-photo--loading" role="status" aria-label={`${label} 사진을 불러오는 중`} />;
  if (status === 'failed' || current?.status !== 'ready') return <div className="review-inventory-photo review-inventory-photo--failed" role="img" aria-label={`${label} 사진을 받아오지 못했어요`}>
    <span className="review-inventory-photo-emoji" aria-hidden="true">😢</span>
    <strong>이미지를 받아오지 못했어요</strong>
    <p>품목 정보는 그대로 확인할 수 있어요.</p>
  </div>;
  return <div className="review-inventory-photo"><img src={current.src} alt={`${label} 분석 사진`} onError={() => path && setPhoto({ path, status: 'failed' })} /></div>;
}
